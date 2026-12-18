using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using Anthropocene.Simulation;
using static LandscapeCases;

// Cross an owner's complete menu with simultaneous rival drafts. Never
// give a settlement, a counterparty proposal or a score to a proposing actor.
internal static class RivalCases
{
    private sealed class Trial
    {
        public string fingerprint { get; set; }
        public int owner { get; set; }
        public Dictionary<int, Proposal> rivals { get; set; }
        public Proposal[] menu { get; set; }
    }

    private static object Run(byte[] image, int[] players, PlanningResult ai, Trial trial, Proposal mine)
    {
        var w = SaveCodec.Load(image);
        int owner = trial.owner;
        var camps = w.Camps.Where(c => c.Player == owner).Select(c => c.Id).ToHashSet();
        var y = new Effects { initial = People(w, camps) };
        var orders = new Dictionary<int, List<Order>>();
        var plans = new Dictionary<int, ElderPlan[]>();
        var hunts = new Dictionary<int, ElderForaging.HuntMode>();
        var manual = new Dictionary<int, Proposal>();
        foreach (int who in players)
        {
            var q = who == owner ? mine : trial.rivals?[who];
            if (q == null)
            {
                orders.Add(who, ai.Orders[who].Select(o => o.Copy()).ToList());
                continue;
            }
            var sites = w.Camps.Where(c => c.Player == who).ToArray();
            var home = sites.Select(c => c.Id).ToHashSet();
            var parties = w.Hunters.Where(h => h.Player == who && h.Population > 0).Select(h => h.Id).ToHashSet();
            if (q.plans.Any(p => !home.Contains(p.Camp)) || q.hunts.Keys.Any(id => !parties.Contains(id)) ||
                q.orders.Any(o => o.Economy != null || o.Kind == OrderKind.Economy ||
                    (!home.Contains(o.Entity) && !parties.Contains(o.Entity))) ||
                parties.Any(id => !q.orders.Any(o => o.Entity == id)))
                throw new InvalidOperationException("Invalid controller");
            foreach (var c in sites.Where(c => c.Population > 0 && CultivationEconomy.EconomyEnabled(w, c)))
                if (!q.plans.Any(p => p.Camp == c.Id) && !q.orders.Any(o => o.Entity == c.Id &&
                    (o.Kind == OrderKind.Move || o.Kind == OrderKind.Dispatch)))
                    throw new InvalidOperationException("Missing economic decision");
            manual.Add(who, q);
            orders.Add(who, q.orders.Select(o => o.Copy()).ToList());
            if (q.plans.Length > 0) plans.Add(who, q.plans);
            foreach (var pair in q.hunts) hunts.Add(pair.Key, pair.Value);
        }
        var p = ElderDecision.Prepare(w, orders, plans, hunts: hunts, controlledPlayers: manual.Keys);
        if (p.Rejections.Count > 0 || w.Camps.Any(c => manual.ContainsKey(c.Player) && p.AutomatedCamps.Contains(c.Id)))
            throw new InvalidOperationException("Rejected or delegated order");
        p.Traces.AddRange(ai.Traces.Where(x => !manual.ContainsKey(x.Player)).OrderBy(x => x.Player));
        var r = new TurnResolver().Resolve(w, p);
        var receipts = ElderDecision.Receipts(p, r, manual.Keys);
        foreach (var pair in manual)
        {
            var accepted = receipts[pair.Key];
            if (accepted.Length != pair.Value.plans.Length) throw new InvalidOperationException("Missing receipt");
            foreach (var a in accepted)
            {
                var submitted = pair.Value.plans.Single(q => q.Camp == a.Camp);
                if (submitted.Idle != a.Idle || !submitted.Intent.Assignments.Select(q => (q.Role, q.Population)).OrderBy(q => q.Role)
                    .SequenceEqual(a.Accepted.Assignments.Select(q => (q.Role, q.Population)).OrderBy(q => q.Role)))
                    throw new InvalidOperationException("Changed workforce");
            }
        }
        Observe(y, camps, r, w);
        y.firstFood = y.food;
        y.firstPeople = y.people;
        y.firstRequired = y.required;
        y.firstYears = y.years;
        y.firstSlaughter = y.slaughter;
        y.firstHarvest = y.harvest;
        var first = new
        {
            r.StartDays,
            r.Duration,
            required = r.Demographics.Sum(x => x.FoodRequired),
            received = r.Demographics.Sum(x => x.FoodReceived),
            births = r.Demographics.Sum(x => x.GrossBirths),
            deaths = r.Demographics.Sum(x => x.GrossDeaths),
            trades = r.Trades.Count,
            localTrades = y.deliveries
        };
        if (w.Camps.Count > 0)
        {
            var all = w.Camps.Select(c => c.Id).ToHashSet();
            Observe(y, camps, Native(w, all), w);
        }
        // Only the physical channels populated above enter the comparison.
        return new { y, first };
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 4 || args[3] is not ("views" or "settle")) return 2;
        var shape = Enum.Parse<WorldShape>(args[1]);
        int t = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (t is not (6 or 21 or 51)) return 2;
        var w = World(83, shape);
        for (int i = 0; i < t; i++) Native(w);
        var image = SaveCodec.Save(w);
        w = SaveCodec.Load(image);
        // SaveCodec excludes generation stopwatches from authoritative equality.
        string fingerprint = SaveCodec.Fingerprint(w);
        var players = w.Camps.Where(c => c.Population > 0).Select(c => c.Player)
            .Union(w.Hunters.Where(h => h.Population > 0).Select(h => h.Player)).OrderBy(q => q).ToArray();
        var json = new JsonSerializerOptions { IncludeFields = true };
        if (args[3] == "views")
        {
            var views = players.ToDictionary(i => i, i => ElderObservation.Build(w, i));
            Console.WriteLine(JsonSerializer.Serialize(new { t, shape = shape.ToString(), fingerprint, views }, json));
            return 0;
        }
        var input = new JsonSerializerOptions
        {
            IncludeFields = true,
            Converters = { new JsonStringEnumConverter() },
            UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
        };
        var ai = AiPlanning.Decide(w);
        string line;
        while ((line = Console.ReadLine()) != null)
        {
            var q = JsonSerializer.Deserialize<Trial>(line, input);
            if (q.fingerprint != fingerprint || !players.Contains(q.owner) || q.menu.Length < 1 ||
                (q.rivals != null && (!q.rivals.Keys.OrderBy(i => i).SequenceEqual(players.Where(i => i != q.owner)) ||
                                    q.rivals.Values.Any(r => r == null))))
                throw new InvalidOperationException("Mismatched origin or controller");
            var native = Run(image, players, ai, q, null);
            var alternatives = q.menu.Select(order => Run(image, players, ai, q, order)).ToArray();
            Console.WriteLine(JsonSerializer.Serialize(new { native, alternatives }, json));
        }
        return 0;
    }
}
