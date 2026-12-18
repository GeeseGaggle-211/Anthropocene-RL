using System;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

// Research harness only. No production host or gameplay changes. Use the same
// executable for emitting frozen roots and for validating/settling proposals.
internal static class CapitalProbe
{
    public static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] is "--food-risk" or "--reserves" or "--relief" or "--household")
            return FoodRiskCases.Emit(args);
        if (args.Length > 0 && args[0] == "--participation") return TradeParticipation.Emit(args);
        LandscapeCases.DetailedFood = args.Length > 0 && args[0] is "--union-food" or "--landscape-food"
            or "--union-preview" or "--landscape-preview";
        if (args.Length > 0 && args[0] is "--union-preview" or "--union-outlook") return UnionCases.Emit(args);
        if (args.Length > 0 && args[0] is "--landscape-preview" or "--landscape-outlook")
            return LandscapeCases.Emit(args);
        if (args.Length > 0 && args[0] is "--union" or "--union-zero" or "--union-supplies" or "--union-offers" or "--union-food") return UnionCases.Emit(args);
        if (args.Length > 0 && args[0] is "--horizon" or "--horizon-ordinary") return HorizonCases.Emit(args);
        if (args.Length > 0 && args[0] == "--practice") return PracticeCases.Emit(args);
        if (args.Length > 0 && args[0] is "--herds" or "--herd-food" or "--herd-gradient" or
            "--herd-ordinary" or "--gradient-ordinary" or "--herd-forecast" or "--gradient-forecast" or "--uneven-fields" or
            "--field-neighbors" or "--field-transfer")
            return HerdCases.Emit(args);
        if (args.Length > 0 && args[0] == "--harvest") return HarvestCases.Emit(args);
        if (args.Length > 0 && args[0] == "--rivals") return RivalCases.Emit(args);
        if (args.Length > 0 && args[0] is "--wego" or "--wego-ordinary") return WegoCases.Emit(args);
        if (args.Length > 0 && args[0] == "--cue") return SkillTransfer.Capacity(args);
        if (args.Length > 0 && args[0] == "--grounds") return GroundTrials.Emit(args);
        if (args.Length > 0 && args[0] == "--transfer") return SkillTransfer.Emit(args);
        if (args.Length > 0 && args[0] is "--rolling" or "--rolling-audit") return RollingMarket.Emit(args);
        if (args.Length > 0 && args[0] is "--supplier-sequence" or "--supplier-receipts" or "--supplier-quiet")
            return RollingMarket.Sequences(args);
        if (args.Length > 0 && args[0] == "--skill-pairs") return SkillPairs.Emit(args);
        if (args.Length > 0 && args[0] is "--landscape" or "--landscape-audit" or "--landscape-supplies"
            or "--landscape-routes" or "--landscape-services" or "--landscape-food") return LandscapeCases.Emit(args);
        if (args.Length > 0 && args[0] == "--opportunity") return OpportunityCases.Emit(args);
        if (args.Length == 2 && (args[0] == "--history" || args[0] == "--history-delay" || args[0] == "--history-reverse"))
            return HistoryCases.Emit(int.Parse(args[1], CultureInfo.InvariantCulture), args[0]);
        if (args.Length == 2 && args[0].StartsWith("--market-", StringComparison.Ordinal))
            return MarketCases.Emit(int.Parse(args[1], CultureInfo.InvariantCulture), args[0]);
        if (args.Length == 2 && (args[0] == "--trade-data" || args[0] == "--trade-execute"))
            return TradeCases.Emit(int.Parse(args[1], CultureInfo.InvariantCulture), args[0] == "--trade-execute");
        if (args.Length == 2 && (args[0] == "--civic-data" || args[0] == "--civic-cross"))
            return CivicCases.Emit(int.Parse(args[1], CultureInfo.InvariantCulture), args[0] == "--civic-cross");
        if (args.Length == 2 && (args[0] == "--workforce-data" || args[0] == "--workforce-roll"))
            return FarmHerdCases.Emit(int.Parse(args[1], CultureInfo.InvariantCulture), transfer: true,
                workforce: new WorkforceCases(args[0] == "--workforce-roll"));
        if (args.Length == 2 && args[0] == "--farm-transfer")
            return FarmHerdCases.Emit(int.Parse(args[1], CultureInfo.InvariantCulture), transfer: true);
        if (args.Length == 1 && args[0] == "--farm-sweep")
            return FarmHerdCases.Emit(83, sweep: true);
        if (args.Length == 2 && args[0] == "--farm-herd")
            return FarmHerdCases.Emit(int.Parse(args[1], CultureInfo.InvariantCulture));
        if (args.Length == 2 && args[0] == "--dependencies")
            return DependencyCases.Emit(int.Parse(args[1], CultureInfo.InvariantCulture));
        if (args.Length != 2 || args[0] != "--roots") return Program.Main(args);
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        int seed = int.Parse(args[1]);
        if (seed != 41 && seed != 43 && seed != 47) return 2;
        var rng = new Random(seed);
        double Range(double min, double max) => min + rng.NextDouble() * (max - min);
        foreach (string regime in new[] { "labor", "materials", "tools", "mixed" })
        for (int index = 0; index < 3; index++)
        {
            var w = Scenarios.Village(seed);
            var camp = w.Camps.Single();
            w.Config.Kilns = new KilnSettings();
            w.Config.TurnDays = (6 + 2 * index) * w.Config.DaysPerYear;
            w.Config.Validate();
            camp.People.NeolithicTechnologies.Add(NeolithicTech.KilnFiring);
            camp.StationaryTurns = 5;
            camp.StationaryYears = 100;
            // Deliberately vary tool grade. The flat physical baseline treats
            // one regular tool as four hand tools and ignores grade productivity.
            double coverage = regime == "tools" || regime == "mixed" ? Range(0.75, 4.5) : 20;
            double regular = Range(0, 1);
            camp.Inventory.HandTools = coverage * (1 - regular);
            camp.Inventory.Tools = coverage * regular / 4;
            camp.Inventory.HousingMaterial = regime == "materials" || regime == "mixed" ? Range(1, 10) : 40;
            int builders = regime == "labor" || regime == "mixed" ? 1 : 6;
            double[] demand = { Range(1, 3), Range(1.5, 4), Range(0.55, 1) };
            Console.WriteLine(JsonSerializer.Serialize(new {
                regime, index, builders, demand, checkpoint = DecisionSession.Encode(SaveCodec.Save(w))
            }));
        }
        return 0;
    }
}
