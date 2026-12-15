using System;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityWorld;
using static OpportunityCases;

internal static class SkillTransfer
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private static string Key(ElderCandidate c) => JsonSerializer.Serialize(c, Json);

    private static double Advice(WorldState w, ElderPlan plan, PlanningIndex index)
    {
        var rows = ElderOutlook.Project(w, 0, plan, index);
        return rows.Where(r => r.Item is "PlantFood" or "AnimalFood" or "AquaticFood")
            .Sum(r => (r.Produced.Low + r.Produced.High) * .5);
    }

    private static void Sample(int seed, int i, Random rng)
    {
        var w = Make(seed, i, "fusion", rng);
        var h = Home(w);
        if (rng.Next(5) != 0) h.Inventory.FishingTools = rng.Next(1, 18);
        else h.Inventory.FishingTools = 0;
        if (rng.Next(5) != 0) h.Inventory.FarmTools = rng.Next(1, 28);
        else h.Inventory.FarmTools = 0;
        if (rng.Next(6) == 0) w.Herds.RemoveAll(t => t.DomesticCamp == h.Id);
        double low = rng.Next(105, 160), high = rng.Next(650, 1300);
        double ask = .4 + 2 * rng.NextDouble();
        var good = i % 2 == 0 ? TradeGood.Food : TradeGood.Cloth;
        var root = SaveCodec.Save(w);
        var basis = ElderObservation.Build(SaveCodec.Load(root), 0);
        var menu = new OpportunityMenu(basis, good, rng).Rolling(h);
        var signatures = new string[16];
        // New held opening pairs. Fit has one draw per root only. Actual
        // amounts never leave the simulator as observations or candidate features.
        foreach (int twin in seed == 83 ? new[] { 0, 1 } : new[] { 0 })
            for (int variant = 0; variant < 16; variant++)
            {
                var decision = SaveCodec.Load(root);
                if (seed == 83)
                {
                    var tile = decision.Tiles[Sea(decision, Home(decision))];
                    tile.PotentialFood = tile.Food = (float)(twin == 0 ? low : high);
                    for (int k = 0; k < 4; k++)
                        tile.Seasons[k].MaxPotentialFood = tile.Seasons[k].MaxFood = (float)tile.Food;
                }
                SkillPairs.Apply(decision, variant);
                var saved = SaveCodec.Save(decision);
                var open = SaveCodec.Load(saved);
                var index = new PlanningIndex(open);
                var view = ElderObservation.Build(open, 0, index);
                var publicMap = new AgentObservationBuilder().BuildForValidation(open, 0, index);
                int band = publicMap.Tiles[Sea(open, Home(open))].PotentialMaximum;
                var handles = Enumerable.Range(0, view.Candidates.Length).ToDictionary(k => Key(view.Candidates[k]));
                // Rebind the exact same requests, even if the tech setting changes
                // support for unrelated actions. No dependence on candidate ordinal.
                var tokens = menu.Select(a => a.tokens.Select(t => new OpportunityToken(
                    handles[Key(basis.Candidates[t.address])], t.x)).ToArray()).ToArray();
                var advice = menu.Select(a => Advice(open, a.plan, index)).ToArray();
                var sig = JsonSerializer.Serialize(new { view, tokens, advice }, Json);
                if (twin == 0) signatures[variant] = sig;
                else if (sig != signatures[variant])
                    throw new InvalidOperationException($"Unpaired observations at {i} mask {variant}");
                var native = Period(SaveCodec.Load(saved), good, ask, native: true);
                var branches = menu.Select((a, j) =>
                {
                    var y = Period(SaveCodec.Load(saved), good, ask, a);
                    return new { tokens = tokens[j], advice = advice[j], first = y.firstLocal, y };
                }).ToArray();
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    index = i,
                    twin,
                    variant,
                    view,
                    band,
                    good,
                    change = false,
                    past = Array.Empty<History>(),
                    branches,
                    native,
                    opposite = (object)null
                }, Json));
            }
    }

    internal static int Capacity(string[] args)
    {
        if (args.Length != 3) return 2;
        var rng = Stream(83, args[1]);
        for (int i = 0; i < int.Parse(args[2], CultureInfo.InvariantCulture); i++)
        {
            var scene = Draw(83, i, args[1], rng);
            var w = SaveCodec.Load(SaveCodec.Save(scene.world));
            var map = new AgentObservationBuilder().BuildForValidation(w, 0, new PlanningIndex(w));
            int tile = Sea(w, Home(w));
            int band = map.Tiles[tile].PotentialMaximum;
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                i,
                band,
                tile,
                scene.view,
                tokens = scene.actions.Select(a => a.tokens)
            }, Json));
        }
        return 0;
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 3) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        int n = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (seed is not (73 or 79 or 83)) return 2;
        var rng = new Random(seed);
        for (int i = 0; i < 5000081; i++) rng.Next();
        for (int i = 0; i < n; i++) Sample(seed, i, rng);
        return 0;
    }
}
