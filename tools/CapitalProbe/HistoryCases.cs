using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

// Laboratory only. A period consists of publication followed by settlement.
// Every subsequent period starts with closed standing schedules.
internal static class HistoryCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private static readonly double[] Bids = { 0, .55, .95, 1.4, 2.25, 4.5 };
    private static readonly TradeGood[] Goods = { TradeGood.Wood, TradeGood.Food, TradeGood.Cloth };
    private static int Water(WorldState w, Camp c) => w.Map.Neighbor(c.Tile, 2);

    internal static WorldState Root(int seed, bool poor, bool timber, bool coastal)
    {
        var rng = new Random(seed);
        var w = FarmHerdCases.Village(seed, .34, 100, seed == 83 ? 44 : seed == 73 ? 36 : 52, rng, out _, out _);
        var h = w.Camps.Single();
        var cfg = w.Config;
        cfg.Players = w.PlayerCount = 2;
        cfg.TradeRange = 8;
        cfg.ContactExpiryTurns = 50;
        cfg.TradeExportLabourShare = 0;
        cfg.NeolithicFishingEnabled = cfg.CorrectedAquaticSeasonalPressureEnabled = true;
        cfg.TurnDays = 91;
        cfg.Validate();
        h.Inventory.Wood = timber ? (seed == 83 ? 94 : seed == 73 ? 86 : 102) : (seed == 83 ? 38 : seed == 73 ? 34 : 42);
        h.Inventory.Stone = h.Inventory.Clay = h.Inventory.HousingMaterial = 0;
        h.Inventory.Cloth = h.Inventory.LightHousingUnits = h.Inventory.FarmTools = 0;
        h.PlantFood = 1500;
        var s = new Camp { Id = w.NextId++, Player = 1, Tile = w.Map.At(14,8), IsVillage = true,
            Population = 160, PlantFood = 2400 };
        s.Inventory.Cloth = 260;
        s.Inventory.Tools = 1000;
        w.Camps.Add(s);
        Ownership.Bind(w);
        foreach (var a in w.Camps)
        {
            a.StationaryTurns = 5;
            a.StationaryYears = 50;
            a.Technology = Technology.Cultivation;
            a.Technologies[(int)Technology.Cultivation] = true;
            a.People.Progression.Era = Era.Neolithic;
            a.EconomicLabor = new EconomicLaborPlan { TradeValues = Closed() };
            var b = a == h ? s : h;
            ContactKnowledge.MemoryOf(w,a.People).Upsert(b.Id,b.Player,b.Tile,w.Turn,ContactSource.Sighting);
            if (!a.People.HasTech(NeolithicTech.Carpentry)) a.People.NeolithicTechnologies.Add(NeolithicTech.Carpentry);
            int cap = a == h && poor ? (seed == 83 ? 40 : seed == 73 ? 32 : 48) :
                (seed == 83 ? 640 : seed == 73 ? 560 : 720);
            // Assign capacity before asking the simulator for a cultivable footprint.
            foreach (int id in w.Map.Radius(a.Tile,1).Where(id => id != Water(w,a)))
            {
                var t = w.Tiles[id];
                t.Cultivated = true;
                t.CultivationOperator = a.Id;
                t.Cultivation = .34f;
                t.CultivationOperatingFraction = 1;
                t.CultivationCapital = Math.Pow(t.Cultivation/cfg.ReferenceIntensity,2);
                t.PotentialFood = cap;
                for (int i = 0; i < 4; i++)
                {
                    t.Seasons[i].MaxPotentialFood = cap;
                    t.Seasons[i].MaxFood = .05f*cap;
                }
            }
        }
        h.Technologies[(int)Technology.Watercraft] = true;
        int water = Water(w,h);
        var sea = w.Tiles[water];
        sea.Cultivated = false;
        sea.CultivationOperator = -1;
        sea.Cultivation = 0;
        sea.CultivationCapital = sea.CultivationOperatingFraction = 0;
        sea.Terrain = Terrain.Shallows;
        sea.ElevationLevel = 0;
        sea.WaterBody = WaterKind.Saltwater;
        sea.Freshwater = 0;
        sea.FreshwaterSource = FreshwaterSource.None;
        int fish = coastal ? (seed == 83 ? 460 : 500) : (seed == 83 ? 60 : 50);
        sea.Food = sea.PotentialFood = fish;
        sea.NaturalVegetationPotential = sea.CurrentVegetation = VegetationTier.High;
        for (int i = 0; i < 4; i++)
        {
            sea.Seasons[i].MaxFreshwater = 0;
            sea.Seasons[i].MaxFood = sea.Seasons[i].MaxPotentialFood = fish;
        }
        h.People.Memory.Explored.Add(water,w.Turn);
        return w;
    }

    private static TradeValueSchedule Term(TradeGood g, double marginal, double stock, double keep)
    {
        double n = g == TradeGood.Wood ? 38 : g == TradeGood.Food ? 1600 : 160;
        return new TradeValueSchedule { Good = g, Exponential = true, K = 1, N = n,
            V = marginal*Math.Exp(stock/n), Floor = keep };
    }
    private static List<TradeValueSchedule> Closed()
        => Goods.Select(g => Term(g,0,0,100000)).ToList();

    private static List<TradeValueSchedule> Prices(Camp c, TradeGood import, double bid, bool tight, bool history, bool held)
    {
        if (bid == 0 && c.Player == 0) return Closed();
        bool home = c.Player == 0;
        double stock = import == TradeGood.Food ? c.Food : c.Inventory.Cloth;
        double ask = tight ? (held ? 1.85 : 2.15) : (held ? .68 : .55);
        var prices = Closed();
        // Diagnostic comparators. The supplier never sees this selector.
        if (home && bid == -1) return prices.Where(t => t.Good != import && t.Good != TradeGood.Wood).ToList();
        bool reserve = home && bid == -2;
        if (reserve) bid = 4.5;
        prices[0] = Term(TradeGood.Wood,1,c.Inventory.Wood,home && history ? Math.Max(0,c.Inventory.Wood-6) : reserve ? 16 : 0);
        prices[import == TradeGood.Food ? 1 : 2] = Term(import,home ? bid : ask,stock,
            home ? 100000 : import == TradeGood.Food ? 400 : 15);
        return prices;
    }

    private static ElderPlan Plan(WorldState w, Camp c, List<TradeValueSchedule> terms, int route, bool build)
    {
        int fish = route == 2 ? 24 : route == 3 ? 6 : 0;
        int herd = route == 1 ? 24 : route == 3 ? 12 : 0;
        int carpenters = build ? 16 : 0;
        var intent = EconomicIntent.From(c);
        intent.AutomationTurns = 0;
        intent.Labor = new EconomicLaborPlan { TradeValues = terms };
        intent.Assignments = new List<PopulationAssignment>();
        intent.ManagedBreedingIntensity = 0;
        intent.HerdTargetSet = false;
        void Job(string role, int n)
        {
            if (n > 0) intent.Assignments.Add(new PopulationAssignment { Role = role, Population = n });
        }
        Job(WorkforceRoles.Farmer,c.Population-herd-fish-carpenters);
        Job(WorkforceRoles.Herder,herd);
        Job(WorkforceRoles.Fisher,fish);
        Job(WorkforceRoles.Carpenter,carpenters);
        return new ElderPlan { Camp = c.Id, Intent = intent,
            Work = build ? new[] { new ElderWork { Good = CraftGood.FarmTools, Quantity = 60 } } : Array.Empty<ElderWork>(),
            Grounds = fish == 0 ? null : new[] { new ElderForaging.GroundRequest { Tile = Water(w,c), Effort = 1 } } };
    }

    private static object Run(WorldState w, TradeGood import, double bid, int route, bool tight)
    {
        var h = w.Camps.Single(c => c.Player == 0);
        var s = w.Camps.Single(c => c.Player == 1);
        double wood = h.Inventory.Wood, peerWood = s.Inventory.Wood;
        bool history = route == 3;
        for (int step = 0; step < 2; step++)
        {
            List<TradeValueSchedule> Terms(Camp c) => step == 0 ?
                Prices(c,import,bid,tight,history,w.Seed == 83) : Closed();
            var plans = new Dictionary<int,ElderPlan[]> {
                [0] = new[] { Plan(w,h,Terms(h),route,step == 1 && !history) },
                [1] = new[] { Plan(w,s,Terms(s),0,step == 1 && !history) }
            };
            double homeFood = h.Food, supplierFood = s.Food;
            var prep = ElderDecision.Prepare(w,new Dictionary<int,List<Order>>(),plans);
            var record = new TurnResolver().Resolve(w,prep);
            if (record.Duration != 91 || w.Camps.Count != 2 || prep.AutomatedCamps.Any())
                throw new InvalidOperationException("Changed market");
            var receipts = ElderDecision.Receipts(prep,record,plans.Keys);
            foreach (var p in plans)
            {
                var got = receipts[p.Key].Single();
                var expected = p.Value[0].Intent;
                if (got.Idle != 0 || !got.Accepted.Assignments.Select(a => (a.Role,a.Population)).OrderBy(a => a.Role)
                    .SequenceEqual(expected.Assignments.Select(a => (a.Role,a.Population)).OrderBy(a => a.Role)) ||
                    !got.Accepted.Labor.TradeValues.Select(t => (t.Good,t.V,t.N,t.K,t.Floor,t.Exponential))
                    .SequenceEqual(expected.Labor.TradeValues.Select(t => (t.Good,t.V,t.N,t.K,t.Floor,t.Exponential))))
                    throw new InvalidOperationException("Changed order");
            }
            if (step == 0)
            {
                if (record.Trades.Any()) throw new InvalidOperationException("Early exchange");
                continue;
            }
            double received = 0, paid = 0;
            foreach (var t in record.Trades)
            {
                bool buyer = t.Requester == h.Id;
                if ((buyer ? t.Want : t.Give) != import || (buyer ? t.Give : t.Want) != TradeGood.Wood)
                    throw new InvalidOperationException($"Unexpected {t.Want} against {t.Give}");
                received += buyer ? t.WantQuantity : t.GiveQuantity;
                paid += buyer ? t.GiveQuantity : t.WantQuantity;
            }
            var d = record.Demographics.Single(x => x.Camp == h.Id);
            var peer = record.Demographics.Single(x => x.Camp == s.Id);
            var result = receipts[0].Single();
            double crafted = result.Work.Sum(x => x.Output);
            if (Math.Abs(peerWood+paid-receipts[1].Single().Production.Sum(x => x.Wood)-s.Inventory.Wood) > 1e-6 ||
                Math.Abs(wood-paid-result.Production.Sum(x => x.Wood)-h.Inventory.Wood) > 1e-6 ||
                Math.Abs(d.InitialReserves-homeFood-(import == TradeGood.Food ? received : 0)) > 1e-6 ||
                Math.Abs(peer.InitialReserves-supplierFood+d.InitialReserves-homeFood)>1e-6) throw new InvalidOperationException("Unbalanced material or food transfer");
            return new { received,paid,crafted,wood=h.Inventory.Wood,food=h.Food,cloth=h.Inventory.Cloth,
                crop=d.TerrestrialFood,products=d.AnimalFood,fish=d.FishFood,peerCrop=peer.TerrestrialFood,
                peerCrafted=receipts[1].Single().Work.Sum(x => x.Output),peerWood=s.Inventory.Wood,peerFood=s.Food,peerCloth=s.Inventory.Cloth };
        }
        throw new InvalidOperationException();
    }

    public static int Emit(int seed, string mode)
    {
        if (seed != 73 && seed != 79 && seed != 83) return 2;
        bool stress = mode != "--history";
        if (stress && seed != 83) return 2;
        foreach (var good in new[] { TradeGood.Food,TradeGood.Cloth })
        foreach (bool poor in new[] { true,false })
        foreach (bool timber in new[] { true,false })
        foreach (bool coastal in new[] { true,false })
        foreach (bool initial in new[] { false,true })
        foreach (bool change in new[] { false,true })
        {
            var w = Root(seed,poor,timber,coastal);
            var prior = new List<object>();
            for (int k = 0; k < 6; k++)
            {
                bool switched = mode == "--history-delay" ? k >= 4 :
                    mode == "--history-reverse" ? k == 3 : k >= 3;
                bool tight = switched && change ? !initial : initial;
                if (k >= 3 && (!stress || k == 5))
                {
                    var saved = SaveCodec.Save(w);
                    var view = ElderObservation.Build(SaveCodec.Load(saved),0);
                    var actions = (from route in Enumerable.Range(0,3) from price in Bids
                        select Run(SaveCodec.Load(saved),good,price,route,tight)).ToArray();
                    var controls = (from route in Enumerable.Range(0,3) from price in new[] {-1d,-2d}
                        select Run(SaveCodec.Load(saved),good,price,route,tight)).ToArray();
                    var probe = Run(SaveCodec.Load(saved),good,2,3,tight);
                    Console.WriteLine(JsonSerializer.Serialize(new {good,poor,timber,coastal,initial,change,age=k-3,view,prior,actions,controls,probe},Json));
                }
                if (k == 5) break;
                // Record only the actor-facing transaction, including a zero for an unfilled offer.
                double offer = k%2 == 0 ? 3.5 : 1.3;
                Run(w,good,offer,3,tight);
                var observed = ElderObservation.Build(w,0).Entities.Where(e =>
                    e.Kind == ElderEntityKind.Flow && e.Concept == "trade").SelectMany(e => e.Fields).ToArray();
                double Quantity(TradeGood item) => observed.Where(f => f.Unit == "trade." + item).Sum(f => f.Value);
                prior.Add(new { offer, received = Quantity(good), paid = Quantity(TradeGood.Wood) });
            }
        }
        return 0;
    }
}
