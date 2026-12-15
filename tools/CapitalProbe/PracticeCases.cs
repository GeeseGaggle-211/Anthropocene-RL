using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityCases;
using static OpportunityWorld;

internal sealed partial class OpportunityMenu
{
    // Each pair spends exactly the same labor. Only the work request changes.
    internal OpportunityAction[] Practice(Camp home, bool held)
    {
        var basis = Basis(Array.Empty<string>(), true);
        var list = new List<OpportunityAction>();
        double[] bids = { 0, U(.4, 1.5), held ? U(4.5, 6) : U(2, 4.4) };
        double reserve = U(0, 12);
        int margin = (int)(n * (held ? U(.28, .36) : U(.08, .25)));

        void Options(OpportunityAction plan)
        {
            foreach (double bid in bids) list.Add(Quote(home, plan, bid, reserve));
        }

        OpportunityAction Staff(string role, string recipe, bool fishers)
        {
            var intent = basis.plan.Intent.Copy();
            var jobs = new Dictionary<string, int> { [role] = margin };
            if (fishers) jobs["Fisher"] = jobs.GetValueOrDefault("Fisher") + n / 12;
            jobs["Farmer"] = jobs.GetValueOrDefault("Farmer") + n - jobs.Values.Sum();
            var tokens = basis.tokens.Where(t => view.Candidates[t.address].Family != "fish" ||
                jobs.ContainsKey("Fisher")).ToList();
            intent.Assignments = jobs.OrderBy(z => z.Key, StringComparer.Ordinal).Select(z =>
                new PopulationAssignment { Role = z.Key, Population = z.Value }).ToList();
            foreach (var job in intent.Assignments)
                tokens.Add(new(roles[job.Role], new double[] { job.Population }));
            var requests = new List<ElderWork>();
            if (recipe != null)
            {
                double quantity = U(2, 40);
                requests.Add(new ElderWork { Good = Enum.Parse<CraftGood>(recipe), Quantity = quantity });
                tokens.Add(new(work[recipe], new double[] { quantity, 0 }));
            }
            return new(new ElderPlan
            {
                Camp = camp, Intent = intent, Work = requests.ToArray(), Extraction = Array.Empty<ElderExtraction>(),
                Grounds = jobs.ContainsKey("Fisher") ? basis.plan.Grounds : Array.Empty<ElderForaging.GroundRequest>()
            }, basis.orders, tokens);
        }

        foreach (string role in Food) Options(Staff(role, null, false));
        string[] items = { "HandTools", "Pots", "Cloth", "FarmTools", "HerdingTools", "HousingMaterial", "FishingTools" };
        foreach (string item in items)
        {
            string role = specialists.GetValueOrDefault(item, WorkforceRoles.Craftsperson);
            Options(Staff(role, null, true));
            Options(Staff(role, item, true));
        }
        // For this contrast only, workers move between fields and fishing with
        // every other budget, the cloth order and the weaver allocation intact.
        var cloth = list[9 * bids.Length];
        var divert = Staff(specialists.GetValueOrDefault("Cloth", WorkforceRoles.Craftsperson), null, false);
        divert.plan.Work = cloth.plan.Work;
        divert.tokens.Add(cloth.tokens.Single(z => z.address == work["Cloth"]));
        Options(divert);
        for (int i = 0; i < 5; i++)
        {
            var projects = work.Keys.OrderBy(_ => rng.Next()).Take(held ? rng.Next(3, 8) : rng.Next(1, 5)).ToArray();
            Options(Assign(Basis(projects, false), "Farmer", 0));
        }
        return list.ToArray();
    }
}

internal static class PracticeCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private static readonly string[] Skills = NeolithicTech.FirstTier.Concat(Advanced).ToArray();

    private static void Trial(byte[] initial, int index, int mask, bool near, bool cold, bool held,
        TradeGood good, double ask, double[] gaps, int menuKey)
    {
        var w = SaveCodec.Load(initial);
        var s = Home(w).People;
        var tile = w.Tiles[Home(w).Tile];
        for (int k = 0; k < 4; k++)
        {
            tile.Seasons[k].Temperature = cold ? -10 : 19;
            tile.Seasons[k].Moisture = .57f;
        }
        double threshold = w.Config.Neolithic.CraftMasteryThreshold;
        s.NeolithicTechnologies.Clear();
        s.UnlockedSpecialists.Clear();
        s.CraftExperience.Clear();
        for (int i = 0; i < Skills.Length; i++)
        {
            bool known = (mask & (1 << i)) != 0;
            if (known)
            {
                s.NeolithicTechnologies.Add(Skills[i]);
                foreach (var role in WorkforceRoles.All.Where(r => EconomicIntents.RequiredTechnology(r) == Skills[i]))
                    s.UnlockedSpecialists.Add(role);
            }
            s.CraftExperience[Skills[i]] = known ? threshold : threshold - gaps[i];
        }
        var opening = SaveCodec.Save(w);
        var view = ElderObservation.Build(SaveCodec.Load(opening), 0);
        var actions = new OpportunityMenu(view, good, new Random(menuKey)).Practice(Home(w), held);
        object Execute(OpportunityAction a)
        {
            var branch = SaveCodec.Load(opening);
            var h = Home(branch);
            var before = Skills.Select(h.People.HasTech).ToArray();
            double[] Position() => Skills.Select(t => h.People.CraftExperience.GetValueOrDefault(t)).ToArray();
            var original = Position();
            object first = null;
            double production = 0, receipts = 0;
            void Capture(int step, TurnRecord r)
            {
                var d = r.Demographics.Single(t => t.Camp == h.Id);
                production += d.FoodProduced - d.SlaughterFood;
                receipts += d.FoodReceived;
                if (step != 0) return;
                var opened = Skills.Select((t, j) => !before[j] && h.People.HasTech(t) ? 1 : 0).ToArray();
                var credit = Position().Zip(original, (v, u) => v - u).ToArray();
                if (credit.Any(q => q < 0)) throw new InvalidOperationException("Practice lost");
                first = new { opened, credit, production, receipts, d.FishFood, d.AnimalFood,
                    work = Enum.GetValues<CraftGood>().Select(g => r.Production.Where(t => t.Camp == h.Id && t.Good == g)
                        .Sum(t => t.Output)).ToArray() };
            }
            var y = Period(branch, good, ask, a, native: a == null, observeTurn: Capture);
            return new { tokens = a?.tokens, y, first, production, receipts };
        }
        var native = Execute(null);
        var branches = actions.Select(Execute).ToArray();
        Console.WriteLine(JsonSerializer.Serialize(new { index, mask, near, cold, good, view, threshold,
            native, branches }, Json));
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 3) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        int count = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (seed != 73 && seed != 79 && seed != 83) return 2;
        var rng = new Random(seed);
        bool held = seed == 83;
        for (int index = 0; index < count; index++)
        {
            var w = Make(seed, index, held ? "frontier" : "mix", rng);
            // Start with no plant inherited from a capability we are about to vary.
            w.Kilns?.Clear();
            w.Canals?.Clear();
            w.IrrigatedFields?.Clear();
            w.Weirs?.Clear();
            if (index % 3 != 2) Home(w).Inventory.Pots = 0;
            if (index % 3 == 1) Home(w).Inventory.HandTools = Home(w).Inventory.FarmTools = 0;
            var initial = SaveCodec.Save(w);
            int mixed = rng.Next(1, 31);
            var good = new[] { TradeGood.Food, TradeGood.Pots, TradeGood.Cloth, TradeGood.FarmTools,
                TradeGood.HandTools, TradeGood.Clay, TradeGood.Stone, TradeGood.HousingMaterial }[index % 8];
            double ask = .35 + 2 * rng.NextDouble();
            var a = Skills.Select(_ => .01 + rng.NextDouble() * (held ? 1.75 : .8)).ToArray();
            var b = Skills.Select(_ => (held ? 2 : 4) + rng.NextDouble() * 85).ToArray();
            int menuKey = rng.Next();
            foreach (int mask in held ? new[] { 0, 31, mixed } : new[] { 0, 31 })
            {
                foreach (bool cold in held ? new[] { false, true } : new[] { (index / 2 + seed / 2) % 2 == 0 })
                {
                    Trial(initial, index, mask, false, cold, held, good, ask, b, menuKey);
                    Trial(initial, index, mask, true, cold, held, good, ask, a, menuKey);
                }
            }
        }
        return 0;
    }
}
