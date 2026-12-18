using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Anthropocene.Simulation;

// Generate diagnostic roots and inspect committed outcomes. All live
// decisions go through the actual production DecisionSession protocol.
internal static class WegoCases
{
    private static int Population(WorldState w) => w.Camps.Sum(c => c.Population) + w.Hunters.Sum(h => h.Population);

    private static object Totals(WorldState w)
    {
        var camps = w.Camps.Where(c => w.LinkedPopulation(c) > 0).ToArray();
        var groups = camps.Select(c => c.People).Distinct().ToArray();
        return new
        {
            people = Population(w),
            parties = w.Hunters.Sum(h => h.Population),
            camps = camps.Length,
            residents = camps.Count(c => c.Population > 0),
            stock = camps.Sum(c => c.Food),
            herds = w.Herds.Where(x => x.DomesticCamp >= 0).Sum(x => x.Animals),
            skills = LandscapeAudit.Technologies(groups).GroupBy(x => x).ToDictionary(g => g.Key, g => g.Count()),
            w.Days,
            w.Turn
        };
    }

    private static object Account(WorldState w, int steps)
    {
        var rows = w.History.TakeLast(steps).ToArray();
        if (rows.Length != steps || steps != 0 && rows[^1].Turn != w.Turn && rows[^1].Turn + 1 != w.Turn)
            throw new InvalidOperationException("Missing terminal record");
        var intervals = rows.Select(r =>
        {
            var d = r.Demographics;
            return new
            {
                r.StartDays,
                r.Duration,
                required = d.Sum(t => t.FoodRequired),
                consumed = d.Sum(t => t.FoodConsumed),
                missing = d.Sum(t => Math.Max(0, t.FoodRequired - t.FoodConsumed)),
                received = d.Sum(t => t.FoodReceived),
                production = d.Sum(t => t.FoodProduced),
                fish = d.Sum(t => t.FishFood),
                herd = d.Sum(t => t.AnimalFood),
                land = d.Sum(t => t.TerrestrialFood),
                marine = d.Sum(t => t.LakeFood + t.MarineFood),
                forage = d.Sum(t => t.ForageFood),
                hunt = d.Sum(t => t.HuntFood),
                slaughter = d.Sum(t => t.SlaughterFood),
                exposure = d.Sum(t => t.PersonYears),
                qol = d.Sum(t => t.QoL * t.PersonYears),
                births = d.Sum(t => t.GrossBirths),
                deaths = d.Sum(t => t.GrossDeaths),
                daughters = r.Fissions?.Count ?? 0,
                migrations = r.Migrations?.Count ?? 0,
                trades = r.Trades.Count,
                animals = r.Livestock?.Sum(t => t.Delivered) ?? 0,
                pasture = r.Pastures?.Sum(t => t.Forage) ?? 0,
                traction = r.Traction?.Sum(t => t.AnimalYears) ?? 0,
                dairy = r.ManagedHerds.Sum(t => t.DairyFood),
                expeditions = r.ExpeditionReports?.Count(t => t.Delivered > 0) ?? 0,
                work = r.Production.Count(t => t.Output > 0),
                capital = r.Production.Count(t => t.Output > 0 && NeolithicProduction.IsInfrastructureGood(t.Good)),
                construction = r.Production.Where(t => t.Output > 0).GroupBy(x => x.Good.ToString()).ToDictionary(g => g.Key, g => g.Sum(t => t.Output)),
            };
        }).ToArray();
        return new { closing = Totals(w), intervals };
    }

    internal static int Emit(string[] args)
    {
        if (args.Length == 2 && args[1] == "account")
        {
            string line;
            while ((line = Console.ReadLine()) != null)
            {
                int n = line.IndexOf(' ');
                int steps = int.Parse(line[..n], CultureInfo.InvariantCulture);
                var parts = line[(n + 1)..].Split(':');
                if (parts.Length != 4 || parts[0] != "1" || parts[1] != typeof(DecisionSession).Module.ModuleVersionId.ToString("N"))
                    throw new InvalidOperationException("Unexpected inspection format");
                var bytes = Convert.FromBase64String(parts[3]);
                if (Convert.ToHexString(SHA256.HashData(bytes)) != parts[2])
                    throw new InvalidOperationException("Changed image");
                var w = SaveCodec.Load(bytes);
                if (w.Seed != 83) throw new InvalidOperationException("Expected inspection world");
                Console.WriteLine(JsonSerializer.Serialize(Account(w, steps)));
            }
            return 0;
        }
        if (args.Length != 3) return 2;
        var shape = Enum.Parse<WorldShape>(args[1]);
        var ages = args[2].Split(',').Select(t => int.Parse(t, CultureInfo.InvariantCulture)).ToArray();
        var world = LandscapeCases.World(83, shape);
        for (int t = 0; t <= ages.Max(); t++)
        {
            if (ages.Contains(t))
            {
                var source = world;
                if (args[0] == "--wego-ordinary")
                {
                    source = SaveCodec.Load(SaveCodec.Save(world));
                    TradeParticipation.MovePlayer(source);
                }
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    t,
                    initial = Totals(source),
                    world.Config.DailyConsumption,
                    world.Config.DaysPerYear,
                    checkpoint = DecisionSession.Encode(SaveCodec.Save(source))
                }));
            }
            if (t < ages.Max()) LandscapeCases.Native(world);
        }
        return 0;
    }
}
