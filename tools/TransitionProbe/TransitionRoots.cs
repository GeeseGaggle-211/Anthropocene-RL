using System;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

// Diagnostic starting states only. The normal coordinator owns every subsequent transition.
internal static class TransitionRoots
{
    private static void Emit(WorldState world, string name, int index, int? focal)
    {
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            seed = world.Seed, name, index, focal,
            checkpoint = DecisionSession.Encode(SaveCodec.Save(world))
        }));
    }

    public static int Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args.Length == 0 || args[0] != "--starts") return Program.Main(args);
        if (args.Length != 3 || !int.TryParse(args[1], out int seed) || seed is not (73 or 79 or 83))
            return 2;
        if (args[2] == "Towns")
        {
            var random = new Random(seed);
            for (int i = 0; i < 36; i++)
            {
                string panel = seed != 83 || i % 3 == 0 ? "mix" : i % 3 == 1 ? "fusion" : "frontier";
                var w = OpportunityWorld.Make(seed, i, panel, random);
                string species = HerdCases.Kinds[(i / 3) % (seed == 83 ? 8 : 6)];
                UnionCases.Endow(w, species, random, seed == 83);
                int focal = TradeParticipation.OrdinarySlot(w);
                Emit(w, panel, i, focal);
            }
            return 0;
        }
        if (args[2] is not ("Continents" or "Pangaea" or "Archipelagos")
            || (args[2] == "Archipelagos" && seed != 83)) return 2;
        var shape = Enum.Parse<WorldShape>(args[2]);
        var world = LandscapeCases.World(seed, shape);
        for (int t = 1; t <= 51; t++)
        {
            LandscapeCases.Native(world);
            if (t is 6 or 21 or 51) Emit(world, args[2], t, null);
        }
        return 0;
    }
}
