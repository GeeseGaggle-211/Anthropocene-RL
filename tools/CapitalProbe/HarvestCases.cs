using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityCases;

internal static class HarvestCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };

    private static void Near(double a, double b)
    {
        if (!double.IsFinite(a) || !double.IsFinite(b) || Math.Abs(a - b) > 1e-6 * Math.Max(1, Math.Abs(b)))
            throw new InvalidOperationException("Unreconciled food sources.");
    }

    internal static object Flows(TurnRecord r, int camp)
    {
        var d = r.Demographics.Single(z => z.Camp == camp);
        double Of(string kind) => r.Transfers.Where(x => x.Entity == camp && x.Kind == kind).Sum(x => x.Food);
        double land = Of("Gathering"), crop = Of("Cultivation");
        Near(land + crop, d.TerrestrialFood);
        Near(Of("Marine gathering"), d.MarineFood);
        Near(Of("Aquatic gathering"), d.LakeFood);
        Near(d.FoodProduced, land + crop + d.LakeFood + d.MarineFood + d.FishFood +
            d.HuntFood + d.ForageFood + d.SlaughterFood + d.AnimalFood);
        if (d.FoodReceived > d.FoodProduced + 1e-6) throw new InvalidOperationException("Negative harvest loss.");
        return new
        {
            land,
            crop,
            lake = d.LakeFood,
            marine = d.MarineFood,
            fishing = d.FishFood,
            products = d.AnimalFood,
            hunt = d.HuntFood,
            forage = d.ForageFood,
            slaughter = d.SlaughterFood,
            gross = d.FoodProduced,
            wasted = d.FoodProduced - d.FoodReceived,
            receipts = d.FoodReceived,
            consumed = d.FoodConsumed,
            required = d.FoodRequired,
            missing = Math.Max(0, d.FoodRequired - d.FoodConsumed)
        };
    }

    internal sealed class Sources
    {
        public double crop, terrestrial, lake, marine, fishing, products, forage, hunt, slaughter;
    }

    // Measure only the camps present at the start of this resolution.
    // The next resolution may also contain their new daughter camps.
    internal static Sources Summarize(TurnRecord r, HashSet<int> camps)
    {
        var summaries = r.Demographics.Where(x => camps.Contains(x.Camp)).ToArray();
        var living = summaries.Select(s => s.Camp).ToHashSet();
        double Of(string kind) => r.Transfers.Where(x => living.Contains(x.Entity) && x.Kind == kind).Sum(x => x.Food);
        var s = new Sources
        {
            crop = Of("Cultivation"), terrestrial = Of("Gathering"),
            lake = summaries.Sum(x => x.LakeFood), marine = summaries.Sum(x => x.MarineFood),
            fishing = summaries.Sum(x => x.FishFood), products = summaries.Sum(x => x.AnimalFood),
            forage = summaries.Sum(x => x.ForageFood), hunt = summaries.Sum(x => x.HuntFood),
            slaughter = summaries.Sum(x => x.SlaughterFood)
        };
        Near(s.crop + s.terrestrial, summaries.Sum(x => x.TerrestrialFood));
        Near(s.lake, Of("Aquatic gathering"));
        Near(s.marine, Of("Marine gathering"));
        Near(s.crop + s.terrestrial + s.lake + s.marine + s.fishing + s.products + s.forage + s.hunt + s.slaughter,
            summaries.Sum(x => x.FoodProduced));
        return s;
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 4) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        string panel = args[2];
        int n = int.Parse(args[3], CultureInfo.InvariantCulture);
        var rng = Stream(seed, panel);
        for (int index = 0; index < n; index++)
        {
            var scene = Draw(seed, index, panel, rng);
            var save = SaveCodec.Save(scene.world);
            int camp = OpportunityWorld.Home(scene.world).Id;
            object Run(OpportunityAction action)
            {
                var periods = new object[2];
                var y = Period(SaveCodec.Load(save), scene.good, scene.ask, action, native: action == null,
                    observeTurn: (step, record) => periods[step] = Flows(record, camp));
                if (periods.Any(x => x == null)) throw new InvalidOperationException("Missing interval.");
                return new { y, tokens = action?.tokens, periods };
            }
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                index, scene.good, scene.change, scene.past, scene.view,
                native = Run(null),
                branches = scene.actions.Select(Run).ToArray()
            }, Json));
        }
        return 0;
    }
}
