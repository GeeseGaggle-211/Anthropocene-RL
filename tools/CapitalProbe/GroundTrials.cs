using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityCases;
using static OpportunityWorld;

internal static class GroundTrials
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };

    internal static int Emit(string[] args)
    {
        if (args.Length != 3) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        int count = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (seed is not (73 or 79 or 83)) return 2;
        var rng = new Random(seed);
        for (int i = 0; i < 6100019; i++) rng.Next();
        for (int i = 0; i < count; i++) Opening(seed, i, rng);
        return 0;
    }

    private static void Opening(int seed, int index, Random rng)
    {
        bool held = seed == 83;
        var w = Make(seed, index, "fusion", rng);
        var h = Home(w);
        int mask = held && index % 4 < 2 ? 15 : rng.Next(15);
        if (rng.Next(5) != 0) h.Inventory.FishingTools = rng.Next(1, 18);
        if (rng.Next(5) == 0) w.Herds.RemoveAll(t => t.DomesticCamp == h.Id);
        SkillPairs.Apply(w, mask);
        int tileId = Sea(w, h);
        var good = index % 2 == 0 ? TradeGood.Food : TradeGood.Cloth;
        bool change = index % 8 < 4;
        double low = .35 + .55 * rng.NextDouble(), high = 1.5 + 1.2 * rng.NextDouble();
        double ask = index % 16 < 8 ? high : low;
        double next = change ? (index % 16 < 8 ? low : high) : ask;
        int first = rng.Next(), second = rng.Next();
        int[] starting = held ? new[] { rng.Next(105, 160), rng.Next(650, 1300) } : new[] { rng.Next(105, 1300) };
        var initial = SaveCodec.Save(w);
        string observed = null;
        for (int twin = 0; twin < starting.Length; twin++)
        {
            var state = SaveCodec.Load(initial);
            var tile = state.Tiles[tileId];
            tile.PotentialFood = tile.Food = starting[twin];
            for (int k = 0; k < 4; k++)
                tile.Seasons[k].MaxPotentialFood = tile.Seasons[k].MaxFood = (float)tile.Food;
            var bytes = SaveCodec.Save(state);
            var v = ElderObservation.Build(SaveCodec.Load(bytes), 0);
            var actions = new OpportunityMenu(v, good, new Random(first)).Matched(Home(state));
            var signature = JsonSerializer.Serialize(new { v, actions = actions.Select(a => a.tokens) }, Json);
            if (twin == 0) observed = signature;
            else if (observed != signature) throw new InvalidOperationException($"Unequal lake views at {index}");
            for (int probe = 0; probe < 2; probe++)
            {
                var physical = SaveCodec.Load(bytes);
                var action = actions[1 + 6 * probe];
                var experience = new List<ElderForaging.FishingReceipt>();
                var opening = Period(physical, good, ask, action, observeGround: experience.Add);
                if (experience.Count != 2 || Math.Abs(experience.Sum(x => x.Food) - opening.fish) > 1e-5)
                    throw new InvalidOperationException("Mismatched owner catch");
                var frozen = SaveCodec.Save(physical);
                var current = SaveCodec.Load(frozen);
                var lookup = new PlanningIndex(current);
                var view = ElderObservation.Build(current, 0, lookup);
                double paid = Observed(view, TradeGood.Wood);
                double received = Observed(view, good) + (good == TradeGood.Cloth ? Observed(view, TradeGood.AnimalFabric) : 0);
                if (Math.Abs(paid - opening.paid) > 1e-5 || Math.Abs(received - opening.received) > 1e-5)
                    throw new InvalidOperationException("Mismatched owner trade");
                var past = new[] { new History(OpportunityMenu.Bid(v, action), received, paid) };
                int band = new AgentObservationBuilder().BuildForValidation(current, 0, lookup).Tiles[tileId].PotentialMaximum;
                var menu = new OpportunityMenu(view, good, new Random(second)).Rolling(Home(current));
                var native = Period(SaveCodec.Load(frozen), good, next, native: true);
                var branches = menu.Select(a =>
                {
                    var y = Period(SaveCodec.Load(frozen), good, next, a);
                    return new { a.tokens, first = y.firstLocal, y };
                }).ToArray();
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    index,
                    mask,
                    twin,
                    probe,
                    good,
                    change,
                    view,
                    band,
                    past,
                    experience,
                    opening,
                    native,
                    branches,
                    opposite = (object)null
                }, Json));
            }
        }
    }
}
