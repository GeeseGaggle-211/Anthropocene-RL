using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityWorld;

internal static class OpportunityCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private static readonly TradeGood[] Imports = { TradeGood.Food, TradeGood.Cloth, TradeGood.HousingMaterial,
        TradeGood.Food, TradeGood.Pots, TradeGood.FarmTools, TradeGood.Food, TradeGood.HandTools,
        TradeGood.LightHousing, TradeGood.Food, TradeGood.Stone, TradeGood.Clay };
    private static readonly string[] Technologies = NeolithicTech.FirstTier.Concat(Advanced).ToArray();

    internal sealed class Result
    {
        [System.Text.Json.Serialization.JsonIgnore] public double firstLocal;
        public double land, products, fish, slaughter, received, paid, animals, timber, food, people, intensity;
        public double extraction, expedition, grazing, traction, purchase, sold, payment, shortage, exchange, stratification;
        public double[] outputs = new double[Enum.GetValues<CraftGood>().Length];
        public int[] unlocked;
        public double[] practice;
    }

    internal static ElderPlan Standing(WorldState w, Camp c, TradeGood good, double price, bool peer, bool close)
    {
        var intent = new EconomicIntent
        {
            Labor = new EconomicLaborPlan
            {
                TradeValues = OpportunityMenu.Terms(c, good, close ? 0 : price, peer ? 0 : Math.Max(0, c.Inventory.Wood - 9), peer)
            },
            Pasture = new PasturePolicy { Mode = PastureMode.Home },
            Subsistence = new SubsistencePolicy(),
            Expedition = new ExpeditionPolicy { Mode = ExpeditionMode.Off, AllowScouting = false },
            Livestock = new LivestockPolicy
            {
                Species = "cattle",
                Buy = peer,
                Sell = peer,
                Automatic = false,
                UseTraction = close && !peer && c.LivestockPolicy?.UseTraction == true,
                TargetAnimals = 25,
                MinimumFoodPerAnimal = 165,
                MaximumFoodPerAnimal = 195,
                MaximumSalePercent = 25
            }
        };
        int spare = c.Population;
        void Reserve(string role, int count)
        {
            if (count <= 0) return;
            intent.Assignments.Add(new PopulationAssignment { Role = role, Population = count });
            spare -= count;
        }
        if (!peer) Reserve("Fisher", c.Population / 8);
        Reserve("Herder", c.Population / 8);
        if (close) Reserve(c.People.HasTech(NeolithicTech.Carpentry) ? "Carpenter" : "Craftsperson", c.Population / 10);
        Reserve("Farmer", spare);
        return new ElderPlan
        {
            Camp = c.Id,
            Intent = intent,
            Extraction = Array.Empty<ElderExtraction>(),
            Work = close ? new[] { new ElderWork { Good = CraftGood.FarmTools, Quantity = 40 } } : Array.Empty<ElderWork>(),
            Grounds = peer ? Array.Empty<ElderForaging.GroundRequest>() :
                new[] { new ElderForaging.GroundRequest { Tile = Sea(w, c), Effort = 1 } }
        };
    }

    internal static void Verify(ElderPlan p, ElderReceipt r)
    {
        var original = p.Intent;
        var got = r.Accepted;
        // Freeze supplies a default labor plan for omitted instructions.
        // Empty and absent trade schedules remain distinguishable.
        var labor = original.Labor ?? new EconomicLaborPlan();
        if (r.Camp != p.Camp || r.Idle != p.Idle || !got.Assignments.Select(a => (a.Role, a.Population)).OrderBy(a => a.Role)
                .SequenceEqual(original.Assignments.Select(a => (a.Role, a.Population)).OrderBy(a => a.Role)) ||
            got.Labor.TradeValues?.Count != labor.TradeValues?.Count ||
            labor.TradeValues != null && !got.Labor.TradeValues.Select(t => (t.Good, t.V, t.N, t.K, t.Floor, t.Exponential))
                .SequenceEqual(labor.TradeValues.Select(t => (t.Good, t.V, t.N, t.K, t.Floor, t.Exponential))) ||
            !got.Labor.Values().SequenceEqual(labor.Values()) ||
            got.Labor.LabourPriceSet != labor.LabourPriceSet || got.Labor.LabourPrice != labor.LabourPrice ||
            got.Labor.FarmLabourPriceSet != labor.FarmLabourPriceSet || got.Labor.FarmLabourPrice != labor.FarmLabourPrice ||
            got.Labor.FulfilmentPositionSet != labor.FulfilmentPositionSet || got.Labor.FulfilmentPosition != labor.FulfilmentPosition ||
            got.Pasture?.Stamp != original.Pasture?.Stamp || got.Livestock?.Stamp != original.Livestock?.Stamp ||
            got.Subsistence?.Stamp != original.Subsistence?.Stamp || got.ManagedBreedingIntensity != original.ManagedBreedingIntensity ||
            got.HerdTargetSet != original.HerdTargetSet || got.HerdTarget != original.HerdTarget ||
            got.Expedition?.Stamp != original.Expedition?.Stamp || got.Focus != original.Focus ||
            !p.Work.Select(x => (x.Good, x.Quantity)).SequenceEqual(r.Work.Select(x => (x.Good, x.Requested))))
            throw new InvalidOperationException("Native receipt changed the requested intervention");
    }

    // One policy decision, then a common continuation rule. A price first
    // participates in the second handshake. No branch sees the other orders.
    internal static Result Period(WorldState w, TradeGood good, double ask,
        OpportunityAction action = null, bool native = false, double history = 0,
        Action<ElderForaging.FishingReceipt> observeGround = null, Action<int, TurnRecord> observeTurn = null,
        int owner = 0, bool nativeOpeningOnly = false)
    {
        var h = w.Camps.Single(c => c.Player == owner);
        var s = Peer(w);
        var result = new Result();
        var learnt = Technologies.Select(t => h.People.HasTech(t)).ToArray();
        double[] Practice() => Technologies.Select(t => h.People.CraftExperience.GetValueOrDefault(t)).ToArray();
        var before = Practice();
        double opening = h.Food, wood = h.Inventory.Wood;
        for (int step = 0; step < 2; step++)
        {
            var orders = new Dictionary<int, List<Order>> { [owner] = step == 0 && action != null ? action.orders : new List<Order>() };
            var plans = new Dictionary<int, ElderPlan[]> { [1] = new[] { Standing(w, s, good, ask, true, step == 1) } };
            bool automatic = native && (step == 0 || !nativeOpeningOnly);
            if (automatic) h.EconomyAutomationTurns = -1;
            else plans[owner] = new[] { step == 0 && action != null ? action.plan : Standing(w, h, good, history, false, step == 1) };
            var prep = ElderDecision.Prepare(w, orders, plans);
            if (prep.Rejections.Count != 0) throw new InvalidOperationException("Rejected order");
            if (prep.AutomatedCamps.Contains(h.Id) != automatic || prep.AutomatedCamps.Contains(s.Id))
                throw new InvalidOperationException("Unexpected staffing authority");
            var resolver = new TurnResolver();
            var record = resolver.Resolve(w, prep);
            observeTurn?.Invoke(step, record);
            if (observeGround != null)
                observeGround(resolver.LastFishing.Single(x => x.Player == owner && x.Camp == h.Id && x.Tile == Sea(w, h)));
            if (record.Duration != w.Config.TurnDays || w.Camps.Count != 2 || h.Population <= 0 || s.Population <= 0)
                throw new InvalidOperationException("Interrupted diagnostic horizon");
            var receipts = ElderDecision.Receipts(prep, record, plans.Keys);
            foreach (var (player, p) in plans) Verify(p.Single(), receipts[player].Single());
            if (step == 0 && action != null && ((int)h.CivicFocus != action.orders[0].Target ||
                (int)h.FissionPolicy != action.orders[1].Target || (int)h.ImmigrationPolicy != action.orders[2].Target))
                throw new InvalidOperationException("Changed civic policy");
            foreach (var t in record.Trades)
            {
                bool buyer = t.Requester == h.Id;
                if (!native && (step == 0 || Trade.Descriptor(buyer ? t.Want : t.Give).Curve != Trade.Descriptor(good).Curve ||
                        (buyer ? t.Give : t.Want) != TradeGood.Wood))
                    throw new InvalidOperationException($"Unexpected exchange {t.Want} vs {t.Give}, buyer={buyer}, import={good}, step={step}");
                result.received += buyer ? t.WantQuantity : t.GiveQuantity;
                result.paid += buyer ? t.GiveQuantity : t.WantQuantity;
            }
            var d = record.Demographics.Single(x => x.Camp == h.Id);
            result.land += d.TerrestrialFood;
            result.products += d.AnimalFood;
            result.fish += d.FishFood;
            if (step == 0) result.firstLocal = result.land + result.products + result.fish;
            result.slaughter += d.SlaughterFood;
            result.shortage += Math.Max(0, d.FoodRequired - d.FoodConsumed);
            result.extraction += record.MaterialTransfers.Where(t => t.Camp == h.Id && t.Role != "Expedition").Sum(x => x.Amount);
            result.expedition += record.ExpeditionReports?.Where(t => t.Camp == h.Id).Sum(t => t.Delivered) ?? 0;
            result.grazing += record.Pastures?.Where(t => t.Camp == h.Id).Sum(t => t.Forage) ?? 0;
            result.traction += record.Traction?.Where(t => t.Camp == h.Id).Sum(t => t.AnimalYears) ?? 0;
            result.purchase += record.Livestock?.Where(t => t.Buyer == h.Id).Sum(t => t.Delivered) ?? 0;
            result.sold += record.Livestock?.Where(t => t.Seller == h.Id).Sum(t => t.Delivered) ?? 0;
            result.payment += record.Livestock?.Sum(t => (t.Buyer == h.Id ? 1 : -1) * t.Payment) ?? 0;
            if (native)
            {
                foreach (var entry in record.Production.Where(p => p.Camp == h.Id)) result.outputs[(int)entry.Good] += entry.Output;
            }
            else foreach (var entry in receipts[owner].Single().Work) result.outputs[(int)entry.Good] += entry.Output;
        }
        result.unlocked = Technologies.Select((t, i) => !learnt[i] && h.People.HasTech(t) ? 1 : 0).ToArray();
        result.practice = Practice().Zip(before, (x, y) => x - y).ToArray();
        result.food = h.Food - opening;
        result.timber = h.Inventory.Wood - wood;
        result.people = h.Population;
        result.animals = w.Herds.Where(x => x.DomesticCamp == h.Id).Sum(x => x.Animals);
        result.exchange = result.received - .75 * result.paid + .25 * result.outputs[(int)CraftGood.FarmTools];
        result.intensity = CultivationEconomy.Footprint(w, h).Average(i => w.Tiles[i].Cultivation);
        result.stratification = h.CivicStratification;
        return result;
    }

    internal static double Observed(ElderObservation view, TradeGood good) =>
        view.Entities.Where(e => e.Kind == ElderEntityKind.Flow && e.Concept == "trade").SelectMany(e => e.Fields)
            .Where(f => f.Unit == "trade." + good).Sum(f => f.Value);

    internal sealed record History(double offer, double received, double paid);
    internal sealed record Scene(WorldState world, TradeGood good, double ask, double other,
        bool change, List<History> past, OpportunityAction[] actions, ElderObservation view);

    internal static Scene Draw(int seed, int index, string panel, Random rng)
    {
        var w = Make(seed, index, panel, rng);
        var good = Imports[rng.Next(Imports.Length)];
        double low = .4 + .48 * rng.NextDouble(), high = 1.55 + 1.1 * rng.NextDouble();
        bool dear = rng.Next(2) == 1, change = rng.Next(2) == 1;
        double old = dear ? high : low;
        var past = new List<History>();
        int age = rng.Next(3);
        // Keep one mastery outside reach during the warm-up. The complete
        // Dairying + Netmaking + FishWeirs opening is reserved for fusion.
        if (age > 0 && panel != "fusion")
        {
            var owner = Home(w).People;
            string missing = Advanced.Skip(3).First(t => !owner.HasTech(t));
            owner.CraftExperience[missing] = 0;
        }
        for (int k = 0; k < age; k++)
        {
            double offer = 1 + 3.5 * rng.NextDouble();
            Period(w, good, old, history: offer);
            var observed = ElderObservation.Build(w, 0);
            past.Add(new History(offer, Observed(observed, good), Observed(observed, TradeGood.Wood)));
        }
        var view = ElderObservation.Build(SaveCodec.Load(SaveCodec.Save(w)), 0);
        if (Advanced.Skip(3).All(t => Home(w).People.HasTech(t)) != (panel == "fusion"))
            throw new InvalidOperationException("Invalid mastery split");
        var actions = new OpportunityMenu(view, good, rng).Sample(Home(w), panel);
        return new(w, good, dear ^ change ? high : low, dear ^ change ? low : high, change, past, actions, view);
    }

    internal static Random Stream(int seed, string panel)
    {
        if (seed != 73 && seed != 79 && seed != 83) throw new ArgumentException("unexpected seed");
        if (seed != 83 && panel != "mix") throw new ArgumentException("inspection only");
        var rng = new Random(seed);
        int skip = panel switch
        {
            "mix" => 17,
            "fusion" => 1000019,
            "frontier" => 2000029,
            "rolling" => 3000037,
            "controls" => 4000037,
            _ => throw new ArgumentException("unknown panel")
        };
        for (int i = 0; i < skip; i++) rng.Next();
        return rng;
    }

    public static int Emit(string[] args)
    {
        if (args.Length != 4) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture), count = int.Parse(args[3], CultureInfo.InvariantCulture);
        string panel = args[2];
        var rng = Stream(seed, panel);
        for (int i = 0; i < count; i++)
        {
            try
            {
                var scene = Draw(seed, i, panel, rng);
                var snapshot = SaveCodec.Save(scene.world);
                var native = Period(SaveCodec.Load(snapshot), scene.good, scene.ask, native: true);
                var branches = scene.actions.Select(a => new
                {
                    tokens = a.tokens,
                    y = Period(SaveCodec.Load(snapshot), scene.good, scene.ask, a)
                }).ToArray();
                Result[] opposite = seed == 83 && i % 4 == 0 ?
                    scene.actions.Select(a => Period(SaveCodec.Load(snapshot), scene.good, scene.other, a)).ToArray() : null;
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    index = i,
                    scene.good,
                    scene.change,
                    scene.past,
                    scene.view,
                    branches,
                    native,
                    opposite
                }, Json));
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"Seed {seed}, panel {panel}, root {i}: {ex}");
                return 1;
            }
        }
        return 0;
    }
}
