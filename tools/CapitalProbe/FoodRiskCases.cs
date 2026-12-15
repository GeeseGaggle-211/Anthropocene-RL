using System;
using System.Globalization;
using Anthropocene.Simulation;
using static OpportunityWorld;

// Resolve both hidden valuations against the very same full manual requests.
// Stock siblings begin at identical pre-opening physical and random states.
internal static class FoodRiskCases
{
    private static readonly double[] Stocks = { .15, 1.25, 6 };
    private static readonly double[] Asks = { .35, 2.2 };

    internal static int Emit(string[] args)
    {
        if (args.Length is not (3 or 4) || (args.Length == 4 && args[3] != "views")) return 2;
        int start = int.Parse(args[1], CultureInfo.InvariantCulture);
        int count = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (start < 0 || start >= 48 || count <= 0 || count > 48 - start) return 2;
        var rng = new Random(83);
        for (int k = 0; k < 15000439; ++k) rng.Next();
        for (int i = 0; i < start + count; ++i)
        {
            string panel = i % 3 == 0 ? "mix" : i % 3 == 1 ? "fusion" : "frontier";
            var source = Make(83, i, panel, rng);
            string species = HerdCases.Kinds[(i / 3) % 8];
            UnionCases.Endow(source, species, rng, true);
            Home(source).Inventory.Wood = rng.Next(65, 111);
            if (i < start) continue;
            var frozen = SaveCodec.Save(source);
            for (int j = 0; j < Stocks.Length; ++j)
            {
                var w = SaveCodec.Load(frozen);
                var c = Home(w);
                c.AnimalFood = c.AquaticFood = 0;
                c.PlantFood = Stocks[j] * c.Population * w.Config.Consumption * w.Config.GenerationIntervals;
                int owner = TradeParticipation.OrdinarySlot(w);
                UnionCases.Query(w, owner, Stocks.Length * i + j, panel, species, TradeGood.Food, Asks, args.Length == 4);
            }
        }
        return 0;
    }
}
