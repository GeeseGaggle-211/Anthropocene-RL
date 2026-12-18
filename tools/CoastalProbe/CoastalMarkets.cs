using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

// This fixture uses PR #69's normal economy orders and lagged terms exclusively.
internal static class CoastalMarkets
{
    private static readonly string[] Skills = {
        NeolithicTech.Sailing, NeolithicTech.FoodPreservation, SubsistenceTechnology.Netmaking,
        SubsistenceTechnology.Dairying
    };
    private static readonly string[] Roles = { "Farmer", "Herder", "Fisher", "Gatherer", "Weaver", "Potter" };
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private sealed record Offer(int[] Crew, double Bid, double Reserve);

    private static List<TradeValueSchedule> Terms(TradeGood item, bool peer, double price, double floor)
    {
        return Enum.GetValues<TradeGood>().Where(g => g != TradeGood.AnimalFabric).Select(g =>
        {
            bool active = price > 0 && (g == item || g == TradeGood.Wood);
            bool sells = peer ? g == item : g == TradeGood.Wood;
            return new TradeValueSchedule
            {
                Good = g,
                Exponential = true,
                K = 1,
                N = g == TradeGood.Wood ? 80 : g == TradeGood.Food ? 3000 : 80,
                V = active ? (g == TradeGood.Wood ? 1 : price) : 0,
                Floor = active && sells ? floor : 100000
            };
        }).ToList();
    }

    private static WorldState Opening(int seed, Random rng, bool depleted)
    {
        var w = CoastalProbe.Coast(seed, rng);
        if (depleted)
        {
            for (int d = 1; d <= 4; d++)
            {
                var t = w.Tiles[w.Map.At(10 + d, 8)];
                t.Food = 2;
                t.PotentialFood = 4;
                for (int s = 0; s < 4; s++)
                {
                    t.Seasons[s].MaxFood = 2;
                    t.Seasons[s].MaxPotentialFood = 4;
                }
            }
        }
        var h = w.Camps.Single();
        // The original engine exempts the human (player zero) from the trade handshake.
        h.Player = h.People.Player = 1;
        w.Hunters.Single().Player = 1;
        w.PlayerCount = w.Config.Players = 3;
        w.Config.TradeEnabled = w.Config.TradeFoodEnabled = true;
        var peer = new Camp
        {
            Player = 2, SocietyId = 101, Id = w.NextId++, Tile = w.Map.At(6, 8),
            Population = 75, PlantFood = 8000, IsVillage = true, StationaryYears = 50, StationaryTurns = 3
        };
        w.Societies.Add(new Society
        {
            Id = peer.SocietyId, Player = 2, Memory = new ContactMemory(w.Config.Width), Policy = new PolicyState()
        });
        w.Camps.Add(peer);
        Ownership.Bind(w);
        foreach (var c in w.Camps)
        {
            c.People.Progression.Era = Era.Neolithic;
            c.Technologies[(int)Technology.Cultivation] = true;
            c.Technologies[(int)Technology.AnimalHusbandry] = c == h;
            c.Technology = Technology.Cultivation;
            if (!c.People.HasTech(NeolithicTech.Pottery)) c.People.NeolithicTechnologies.Add(NeolithicTech.Pottery);
            c.EconomicLabor = new EconomicLaborPlan { TradeValues = Terms(TradeGood.Food, c == peer, 0, 0) };
            c.EconomyAutomationTurns = 0;
            var other = c == peer ? h : peer;
            ContactKnowledge.MemoryOf(w, c.People).Upsert(other.Id, other.Player, other.Tile, w.Turn, ContactSource.Sighting);
            foreach (int id in w.Map.Radius(c.Tile, 1))
            {
                var t = w.Tiles[id];
                if (t.WaterBody != WaterKind.None) continue;
                t.Cultivated = true;
                t.CultivationOperator = c.Id;
                double intensity = c == h ? .40 : .28;
                t.CultivationCapital = Math.Pow(intensity / w.Config.ReferenceIntensity, 2);
                t.Cultivation = (float)CultivationEconomy.Intensity(w.Config, t.CultivationCapital);
                t.Freshwater = 600;
                t.PotentialFood = c == h ? rng.Next(70, 400) : 4000;
                if (c == peer) t.Food = 700;
                for (int s = 0; s < 4; s++)
                {
                    t.Seasons[s].MaxFreshwater = 600;
                    t.Seasons[s].MaxPotentialFood = (float)t.PotentialFood;
                    t.Seasons[s].MaxFood = (float)t.Food;
                }
            }
        }
        peer.Inventory.Pots = 45;
        peer.Inventory.Wood = 0;
        h.Inventory.Wood = 75;
        h.Inventory.HerdingTools = rng.Next(0, 6);
        h.Inventory.FarmTools = rng.Next(0, 6);
        h.People.CraftExperience[SubsistenceTechnology.Dairying] =
            w.Config.Neolithic.CraftMasteryThreshold - (rng.Next(3) == 0 ? .01 : 120);
        w.Herds.Add(new Herd
        {
            Id = w.NextId++, Tile = h.Tile, OwnerSociety = h.SocietyId,
            DomesticCamp = h.Id, Animals = rng.Next(8, 40),
            Species = new[] { "goat", "cattle", "bison" }[rng.Next(3)]
        });
        w.Config.Validate();
        return w;
    }

    private static object Public(WorldState w, Camp c)
    {
        var o = new AgentObservationBuilder().Build(w, c.Player, recommendEconomy: false, includeCandidateForecasts: false);
        var home = o.Settlements.Single();
        var commodities = new ElderObservationBuilder().Build(w, c.Id, false).Commodities;
        double Stock(string k) => commodities.Single(x => x.Key == k).Stock;
        var animals = o.Herds.Single(h => h.OwnedDomestic);
        if (!animals.Count.Exact) throw new InvalidOperationException("Unknown herd size");
        var supplier = o.KnownSettlements.Single(x => x.Owner == 2);
        var sites = o.FishingGrounds.Where(g => g.Visible).Select(g => new
        {
            ocean = g.WaterEnvironment == EnvironmentKind.Ocean,
            dist = w.Map.Distance(home.Tile, g.Tile),
            g.AccessibleFood, g.Biomass, g.Productivity, g.Condition
        }).ToArray();
        var fields = o.Tiles.Values.Where(t => t.Land && w.Map.Distance(t.Id, home.Tile) <= 1).ToArray();
        return new
        {
            home.Population, home.FishingTools, home.HerdingTools, o.FoodCondition,
            pots = Stock("Pots"), farmTools = Stock("FarmTools"),
            land = fields.Average(t => t.Food), biomass = fields.Average(t => t.PotentialFood),
            animals.Species, count = animals.Count.Representative, animals.Nutrition, sites,
            distance = w.Map.Distance(home.Tile, supplier.Tile),
            skills = Skills.Select(k => home.Technologies.Contains(k)).ToArray(),
            years = w.Config.TurnDays / w.Config.DaysPerYear
        };
    }

    private static Offer[] Interventions(int n, bool held, Random rng)
    {
        int portion = (int)(n * (held ? .28 + .23 * rng.NextDouble() : .12 + .22 * rng.NextDouble()));
        var crews = new List<int[]>();
        for (int index = 0; index < 4; index++)
        {
            int[] jobs = { 0, n / 10, n / 10, n / 10, 1, 1 };
            jobs[index] += portion;
            jobs[0] += n - jobs.Sum();
            crews.Add(jobs);
        }
        for (int i = 0; i < 4; i++)
        {
            var w = Roles.Select((_, j) => rng.NextDouble() * (j >= 4 ? .25 : 1)).ToArray();
            int[] jobs = w.Select(x => (int)(n * x / w.Sum())).ToArray();
            jobs[rng.Next(4)] += n - jobs.Sum();
            crews.Add(jobs);
        }
        // Stress the range limit even when the common shifts would stop inshore.
        int high = (int)(n * (held ? .82 : .90));
        crews.Add(new[] { 0, 0, high, n - high, 0, 0 });
        crews.Add(new[] { 0, 0, high, n - high - 3, 3, 0 });
        var bids = new[] { 0, .5 + rng.NextDouble(), held ? 3.8 + rng.NextDouble() : 2 + rng.NextDouble() };
        double reserve = rng.Next(0, 35);
        return crews.SelectMany(jobs => bids.Select(bid => new Offer(jobs, bid, bid == 0 ? 0 : reserve))).ToArray();
    }

    private static EconomicIntent Plan(Camp c, TradeGood good, bool peer, double ask, Offer offer)
    {
        var a = EconomicIntent.From(c);
        a.AutomationTurns = 0;
        a.Assignments.Clear();
        int n = c.Population;
        int[] jobs = offer?.Crew ?? (peer ? new[] { n, 0, 0, 0, 0, 0 } :
            new[] { n - n / 8 - n / 4 - n / 6, n / 8, n / 4, n / 6, 0, 0 });
        if (jobs.Sum() != n || jobs.Min() < 0) throw new InvalidOperationException("Bad crew.");
        for (int j = 0; j < Roles.Length; j++) if (jobs[j] > 0)
            a.Assignments.Add(new PopulationAssignment { Role = Roles[j], Population = jobs[j] });
        double floor = peer ? (good == TradeGood.Food ? 500 : 2) : offer?.Reserve ?? 0;
        var terms = Terms(good, peer, peer ? ask : offer?.Bid ?? 0, floor);
        a.Labor = new EconomicLaborPlan { TradeValues = terms };
        return a;
    }

    private static void Check(EconomicIntent a, EconomicIntent b)
    {
        static IEnumerable<(string, int)> Staff(EconomicIntent x) =>
            x.Assignments.Select(t => (t.Role, t.Population)).OrderBy(t => t.Role, StringComparer.Ordinal);
        static IEnumerable<(TradeGood, double, double, double, double, bool)> Price(EconomicIntent x) =>
            x.Labor.TradeValues.Select(v => (v.Good, v.V, v.N, v.K, v.Floor, v.Exponential));
        if (!Staff(a).SequenceEqual(Staff(b)) || !Price(a).SequenceEqual(Price(b)))
            throw new InvalidOperationException("Authority changed.");
    }

    private static object Settle(byte[] save, TradeGood good, double ask, Offer offer)
    {
        var w = SaveCodec.Load(save);
        var h = w.Camps.Single(t => t.Player == 1);
        var p = w.Camps.Single(t => t.Player == 2);
        bool[] before = Skills.Select(h.People.HasTech).ToArray();
        var periods = new object[3];
        for (int step = 0; step < periods.Length; step++)
        {
            bool native = step == 0 && offer == null;
            var a = native ? null : Plan(h, good, false, 0, step == 0 ? offer : null);
            var b = Plan(p, good, true, step == 0 ? ask : 0, null);
            h.EconomyAutomationTurns = native ? -1 : 0;
            var orders = new Dictionary<int, List<Order>> {
                [1] = new List<Order>(),
                [2] = new List<Order> { new Order(OrderKind.Economy, p.Id) { Economy = b } }
            };
            if (!native) orders[1].Add(new Order(OrderKind.Economy, h.Id) { Economy = a });
            var expected = a?.Copy();
            var reference = b.Copy();
            var prepared = TurnPlanner.Prepare(w, orders);
            if (prepared.Rejections.Any() || prepared.AutomatedCamps.Contains(h.Id) != native ||
                prepared.AutomatedCamps.Contains(p.Id))
                throw new InvalidOperationException("Rejected plan or wrong authority: " + string.Join(", ", prepared.Rejections));
            EconomicIntent For(Camp c) => prepared.Orders.Single(o => o.Kind == OrderKind.Economy && o.Entity == c.Id).Economy;
            if (!native) Check(expected, For(h));
            Check(reference, For(p));
            bool sailing = h.People.HasTech(NeolithicTech.Sailing);
            var turn = new TurnResolver().Resolve(w, prepared);
            if (w.Camps.Count != 2 || w.Camps.Any(c => c.Population < 1)) throw new InvalidOperationException("Lost participant.");
            var d = turn.Demographics.Single(z => z.Camp == h.Id);
            double received = 0, wood = 0;
            foreach (var t in turn.Trades)
            {
                bool importing = t.Want == good && t.Give == TradeGood.Wood && t.Requester == h.Id;
                bool exporting = t.Give == good && t.Want == TradeGood.Wood && t.Responder == h.Id;
                if (step != 1 || (!importing && !exporting)) throw new InvalidOperationException("Unexpected trade.");
                received += importing ? t.WantQuantity : t.GiveQuantity;
                wood += importing ? t.GiveQuantity : t.WantQuantity;
            }
            if (offer?.Bid == 0 && turn.Trades.Any()) throw new InvalidOperationException("Opt out did not hold.");
            if ((received > 0) != (wood > 0)) throw new InvalidOperationException("One-sided trade.");
            double offshore = turn.Transfers.Where(t => t.Entity == h.Id && t.Kind == "FisheryHarvest" &&
                w.Tiles[t.Tile].Environment == EnvironmentKind.Ocean).Sum(t => t.Food);
            if (!sailing && offshore > 0) throw new InvalidOperationException("Early ocean use.");
            periods[step] = new
            {
                d.FoodReceived, d.FoodProduced, d.FoodConsumed, d.FoodRequired, d.SlaughterFood,
                d.TerrestrialFood, d.LakeFood, d.MarineFood, d.FishFood, d.AnimalFood, d.HuntFood, d.ForageFood,
                dairy = turn.ManagedHerds.Where(x => x.Camp == h.Id).Sum(x => x.DairyFood),
                d.TradeFood, received, wood, offshore, pots = h.Inventory.Pots, stock = h.Food, people = h.Population,
                remaining = h.Inventory.Wood, animals = w.Herds.Where(x => x.DomesticCamp == h.Id).Sum(x => x.Animals),
                learned = Skills.Select((t, j) => !before[j] && h.People.HasTech(t)).ToArray()
            };
        }
        return periods;
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 3) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        int count = int.Parse(args[2], CultureInfo.InvariantCulture);
        bool supplier = args[0] == "--supplier";
        if (supplier && seed != 83) return 2;
        var rng = new Random(seed);
        for (int i = 0; i < count; i++)
        {
            var w = Opening(seed, rng, (i / 2 + i) % 2 == 0);
            var good = i % 2 == 0 ? TradeGood.Food : TradeGood.Pots;
            double ask = .4 + rng.NextDouble();
            var actions = Interventions(w.Camps.Single(c => c.Player == 1).Population, seed == 83, rng);
            var initial = SaveCodec.Save(w);
            for (int mask = 0; mask < 16; mask++)
            {
                if (seed != 83 && ((mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1) + (mask >> 3)) > 2) continue;
                var world = SaveCodec.Load(initial);
                var c = world.Camps.Single(t => t.Player == 1);
                for (int j = 0; j < Skills.Length; j++) if ((mask & (1 << j)) != 0)
                    c.People.NeolithicTechnologies.Add(Skills[j]);
                var save = SaveCodec.Save(world);
                var view = Public(world, c);
                if (supplier)
                {
                    double expensive = ask * (good == TradeGood.Food ? 20 : 3);
                    var comparison = actions.Select(a => Settle(save, good, expensive, a)).ToArray();
                    Console.WriteLine(JsonSerializer.Serialize(new
                    {
                        i, mask, market = good.ToString(), view, actions, comparison
                    }, Json));
                    continue;
                }
                var native = Settle(save, good, ask, null);
                var outcomes = actions.Select(a => Settle(save, good, ask, a)).ToArray();
                var closed = seed == 83 && i % 4 < 2 ?
                    actions.Select(a => Settle(save, good, 0, a)).ToArray() : null;
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    i, mask, market = good.ToString(), view, actions, outcomes, native, closed
                }, Json));
            }
        }
        return 0;
    }
}
