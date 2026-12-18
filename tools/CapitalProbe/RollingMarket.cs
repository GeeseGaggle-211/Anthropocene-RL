using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityWorld;
using static OpportunityCases;

internal static class RollingMarket
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private const int Steps = 5;
    private sealed record Trial(byte[] start, TradeGood good, double initial, double other, int[] draw,
        int changeAt = 2, bool probe = false);
    private sealed record Input(ElderObservation view, OpportunityAction[] options, object payload);
    private sealed class Live
    {
        private readonly Trial trial;
        internal readonly int index;
        private readonly bool change;
        private readonly List<History> past = new();
        private byte[] state;

        internal Live(Trial t, int i, bool switched)
        {
            trial = t;
            index = i;
            state = t.start;
            change = switched;
        }

        internal Input Request(int step)
        {
            var w = SaveCodec.Load(state);
            var view = ElderObservation.Build(w, 0);
            var menu = new OpportunityMenu(view, trial.good, new Random(trial.draw[step])).Rolling(Home(w), trial.probe);
            return new(view, menu, new { trial.good, view, past, branches = menu.Select(x => new { x.tokens }).ToArray() });
        }

        internal object Select(int step, Input q, int choice, double[][] audit)
        {
            var good = trial.good;
            double price = change && step >= trial.changeAt ? trial.other : trial.initial;
            bool ai = choice == -1;
            var w = SaveCodec.Load(state);
            var action = ai ? null : q.options[choice];
            // This optional audit is produced only after publication. Slot 24
            // asks native to automate the same decision. Only w can advance.
            Result Evaluate(WorldState branch, int j)
            {
                bool automatic = j < 0;
                var option = automatic ? null : q.options[j];
                if (audit == null) return Period(branch, good, price, option, native: automatic);
                double harvest = 0, receipts = 0, eaten = 0;
                int camp = Home(branch).Id;
                var y = Period(branch, good, price, option, native: automatic, observeTurn: (_, record) =>
                {
                    var d = record.Demographics.Single(x => x.Camp == camp);
                    HarvestCases.Flows(record, camp);
                    harvest += d.FoodProduced - d.SlaughterFood;
                    receipts += d.FoodReceived;
                    eaten += d.FoodConsumed;
                });
                audit[automatic ? 24 : j] = new[] { y.land + y.products + y.fish, y.exchange,
                    harvest, receipts, eaten, y.shortage, y.slaughter, y.animals, y.people, y.received, y.paid };
                return y;
            }
            var actual = Evaluate(w, choice);
            // These alternatives are computed only after choice. They never
            // enter the continuing state, the public trace or the next query.
            var cache = new Result[24];
            Result Outcome(int j) => j == choice ? actual : cache[j] ??= Evaluate(SaveCodec.Load(state), j);
            double[] values = ai ? Array.Empty<double>() : Enumerable.Range(0, 3)
                .Select(i => Outcome(choice / 3 * 3 + i).exchange).ToArray();
            double[] food = ai || index % 8 != 0 ? Array.Empty<double>() : Enumerable.Range(0, 8)
                .Select(i => Outcome(3 * i + choice % 3)).Select(y => y.land + y.products + y.fish).ToArray();
            if (audit != null)
            {
                for (int i = 0; i < 24; ++i) Outcome(i);
                if (!ai) Evaluate(SaveCodec.Load(state), -1);
            }
            state = SaveCodec.Save(w);
            double bid = ai ? 0 : OpportunityMenu.Bid(q.view, action);
            if (!ai)
            {
                var close = ElderObservation.Build(SaveCodec.Load(state), 0);
                var received = Observed(close, good) + (good == TradeGood.Cloth ? Observed(close, TradeGood.AnimalFabric) : 0);
                var paid = Observed(close, TradeGood.Wood);
                if (Math.Abs(received - actual.received) > 1e-5 || Math.Abs(paid - actual.paid) > 1e-5)
                    throw new InvalidOperationException("Missing market receipt");
                past.Add(new History(bid, received, paid));
            }
            return new { y = actual, bid, values, food };
        }
    }

    private static Trial[] Starts(int count)
    {
        var rng = Stream(83, "rolling");
        var result = new List<Trial>();
        for (int i = 0; i < count; i++)
        {
            string panel = i % 3 == 0 ? "fusion" : i % 3 == 1 ? "mix" : "frontier";
            var w = Make(83, i, panel, rng);
            double low = .4 + .48 * rng.NextDouble(), high = 1.55 + 1.1 * rng.NextDouble();
            bool expensive = (i / 2) % 2 == 0;
            result.Add(new Trial(SaveCodec.Save(w), i % 2 == 0 ? TradeGood.Food : TradeGood.Cloth,
                expensive ? high : low, expensive ? low : high, Enumerable.Range(0, Steps).Select(_ => rng.Next()).ToArray()));
        }
        return result.ToArray();
    }

    internal static int Sequences(string[] args)
    {
        if (args.Length != 3) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        int count = int.Parse(args[2], CultureInfo.InvariantCulture);
        bool held = seed == 83;
        if (seed is not (73 or 79 or 83) || count < 1 || count > (held ? 48 : 32)) return 2;
        const int steps = 8;
        bool quiet = args[0] == "--supplier-quiet";
        bool probe = quiet || args[0] == "--supplier-receipts";
        if (quiet && !held) return 2;
        var rng = new Random(seed);
        for (int i = 0; i < (probe ? 10832159 : 9075119); ++i) rng.Next();
        for (int i = 0; i < count; i++)
        {
            string panel = !held || i % 3 == 1 ? "mix" : i % 3 == 0 ? "fusion" : "frontier";
            var world = Make(seed, i, panel, rng);
            if (probe) Home(world).Inventory.Wood += 240;
            double low = probe ? .45 + .25 * rng.NextDouble() : .4 + .48 * rng.NextDouble();
            double high = 1.55 + (probe ? .4 : 1.1) * rng.NextDouble();
            bool expensive = (i / 2) % 2 == 0;
            int changeAt = held ? (rng.Next(2) == 0 ? 2 : 5) : rng.Next(3, 5);
            bool pause = (i / 4) % 2 == 0;
            var trial = new Trial(SaveCodec.Save(world), i % 2 == 0 ? TradeGood.Food : TradeGood.Cloth,
                expensive ? high : low, expensive ? low : high,
                Enumerable.Range(0, steps).Select(_ => rng.Next()).ToArray(), changeAt, probe);
            var paths = new[] { new Live(trial, i, false), new Live(trial, i, true) };
            for (int t = 0; t < steps; ++t)
            {
                int job = rng.Next(8);
                // No price, change date or counterfactual outcome can affect
                // which proposal is carried to the next publication.
                int bid = probe
                    ? (quiet || pause && t is 2 or 3 or 5 or 6 ? 0 : 2)
                    : (pause && t is 2 or 3 ? 0 : t < 2 ? rng.Next(1, 3) : rng.Next(3));
                int choice = 3 * job + bid;
                string first = null;
                for (int side = 0; side < 2; ++side)
                {
                    var state = paths[side];
                    var request = state.Request(t);
                    // Serialize the immutable public prefix before Select appends a receipt.
                    var input = JsonSerializer.SerializeToElement(request.payload, Json);
                    if (side == 0) first = input.GetRawText();
                    else if (t <= changeAt && input.GetRawText() != first)
                        throw new InvalidOperationException("Evidence of an unpublished change");
                    var grid = new double[25][];
                    var executed = state.Select(t, request, choice, grid);
                    var labels = new { i, panel, t, side, expensive, changeAt, pause, choice, executed, grid };
                    Console.WriteLine(JsonSerializer.Serialize(new { input, labels }, Json));
                }
            }
        }
        return 0;
    }

    internal static int Participation(int count)
    {
        if (count < 1 || count > 48) return 2;
        int i = 0;
        foreach (var trial in Starts(count))
        {
            for (int side = 0; side < 2; ++side)
            {
                var original = SaveCodec.Load(trial.start);
                var ordinary = SaveCodec.Load(trial.start);
                int owner = TradeParticipation.OrdinarySlot(ordinary);
                for (int t = 0; t < Steps; t++)
                {
                    double ask = side != 0 && t >= trial.changeAt ? trial.other : trial.initial;
                    var old = Period(original, trial.good, ask, native: true);
                    var current = Period(ordinary, trial.good, ask, native: true, owner: owner);
                    Console.WriteLine(JsonSerializer.Serialize(new { i, t, side, old, current }, Json));
                    original = SaveCodec.Load(SaveCodec.Save(original));
                    ordinary = SaveCodec.Load(SaveCodec.Save(ordinary));
                }
            }
            i++;
        }
        return 0;
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 3) return 2;
        int count = int.Parse(args[1], CultureInfo.InvariantCulture);
        int runs = int.Parse(args[2], CultureInfo.InvariantCulture);
        var starts = Starts(count);
        for (int run = 0; run < runs; run++)
        {
            var live = starts.SelectMany((s, i) => new[] { new Live(s, i, false), new Live(s, i, true) }).ToArray();
            for (int t = 0; t < Steps; t++)
                foreach (var group in live.Chunk(16))
                {
                    var inputs = group.Select(x => x.Request(t)).ToArray();
                    Console.WriteLine(JsonSerializer.Serialize(inputs.Select(x => x.payload), Json));
                    int[] picks = JsonSerializer.Deserialize<int[]>(Console.ReadLine());
                    if (picks.Length != inputs.Length || picks.Any(j => j < -1 || j >= 24))
                        throw new InvalidOperationException("Unexpected plan selection");
                    var audit = args[0] == "--rolling-audit"
                        ? group.Select(_ => new double[25][]).ToArray() : null;
                    object Settle(int j)
                    {
                        try { return group[j].Select(t, inputs[j], picks[j], audit?[j]); }
                        catch (Exception ex) { throw new InvalidOperationException($"run {run}, step {t}, opening {group[j].index}, option {picks[j]}", ex); }
                    }
                    Console.WriteLine(JsonSerializer.Serialize(Enumerable.Range(0, group.Length).Select(Settle), Json));
                    if (audit != null) Console.WriteLine(JsonSerializer.Serialize(audit, Json));
                }
        }
        return 0;
    }
}
