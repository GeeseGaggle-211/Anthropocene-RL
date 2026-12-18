using System;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

// Each template generates three matched, constant-total feedstock conditions.
internal static class DependencyCases
{
    internal static int Emit(int seed)
    {
        if (seed != 61 && seed != 67 && seed != 71) return 2;
        var rng = new Random(seed);
        double Draw(double lo, double hi) => lo + (hi - lo) * rng.NextDouble();
        for (int template = 0; template < (seed == 71 ? 3 : 2); template++)
        {
            double total = Draw(2, 5), materials = Draw(.25, 2.5);
            double cover = Draw(2, 7), hand = cover * Draw(.15, .85);
            var demand = new {
                HousingMaterial = Draw(1.5, 4), Housing = Draw(1, 3), FarmTools = Draw(1.5, 4),
                CanalConstruction = Draw(.45, 1), KilnConstruction = Draw(1.5, 4), Pots = Draw(1.5, 4)
            };
            foreach (double wood in new[] { total, total * .5, 0.0 })
            {
                var w = Scenarios.Village(seed);
                var c = w.Camps.Single();
                w.Config.Kilns = new KilnSettings();
                w.Config.TurnDays = (template == 0 ? 6 : template == 1 ? 10 : 8) * w.Config.DaysPerYear;
                w.Config.Validate();
                c.People.NeolithicTechnologies.AddRange(new[] { NeolithicTech.KilnFiring, NeolithicTech.Pottery });
                c.StationaryYears = 100;
                c.StationaryTurns = 5;
                c.Inventory.HandTools = hand;
                c.Inventory.Tools = (cover - hand) / 4;
                c.Inventory.HousingMaterial = materials;
                c.Inventory.Wood = wood;
                c.Inventory.Clay = total - wood;
                Console.WriteLine(JsonSerializer.Serialize(new {
                    template, demand, checkpoint = DecisionSession.Encode(SaveCodec.Save(w))
                }));
            }
        }
        return 0;
    }
}
