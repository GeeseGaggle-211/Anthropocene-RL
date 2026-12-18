using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityWorld;
using static OpportunityCases;

internal sealed partial class OpportunityMenu
{
    internal OpportunityAction[] Longer(Camp home, int destination, bool held)
    {
        var options = Husbandry(home, destination, held).ToList();
        if (!work.TryGetValue("WeirConstruction", out int entry) || !roles.ContainsKey("Builder"))
            throw new InvalidOperationException("No available builder intervention.");

        // Copy the exact farmer program and expenditures. First move an
        // observed integer crew to construction, then order the weir.
        foreach (bool build in new[] { false, true })
            foreach (var initial in options.Take(3).ToArray())
            {
                var p = initial.plan;
                var intent = p.Intent.Copy();
                var farmer = intent.Assignments.Single(a => a.Role == "Farmer");
                int builders = Math.Min(farmer.Population - 1, (int)Math.Ceiling(5 / years));
                if (builders <= 0) throw new InvalidOperationException("Missing builder crew.");
                farmer.Population -= builders;
                var job = intent.Assignments.SingleOrDefault(a => a.Role == "Builder");
                if (job != null) job.Population += builders;
                else intent.Assignments.Add(new PopulationAssignment { Role = "Builder", Population = builders });
                var tokens = initial.tokens.Where(t => view.Candidates[t.address].Family != "assign").ToList();
                foreach (var a in intent.Assignments) tokens.Add(new(roles[a.Role], new double[] { a.Population }));
                var jobs = p.Work.ToList();
                if (build)
                {
                    tokens.Add(new(entry, new double[] { 1, jobs.Count }));
                    jobs.Add(new ElderWork
                    {
                        Good = CraftGood.WeirConstruction,
                        Target = Id(view.Candidates[entry].Target),
                        Quantity = 1
                    });
                }
                options.Add(new(new ElderPlan
                {
                    Camp = camp, Intent = intent, Idle = p.Idle,
                    Extraction = p.Extraction, Grounds = p.Grounds, Work = jobs.ToArray()
                }, initial.orders, tokens));
            }

        var bids = options.Take(3).Select(a => Bid(view, a)).ToArray();
        for (int k = 0; k < 4; k++)
        {
            var projects = work.Keys.OrderBy(_ => rng.Next()).Take(held ? rng.Next(3, 8) : rng.Next(1, 5)).ToArray();
            var a = Assign(Basis(projects, false), "Farmer", 0);
            foreach (double price in bids) options.Add(Quote(home, a, price, 0));
        }
        return options.ToArray();
    }
}

internal static class HorizonCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private const int End = 2184;

    private sealed class Account
    {
        public double days, complete, local, lake, marine, fish, products, slaughter, receipts;
        public double consumed, required, missing, received, paid, purchase, sold, payment;
        public double traction, construction, weir, farmTools, stock, wood, animals, people;
        public double dairy, nets, livingDays, populationDays, grazing, newborn, starved;
        public Account Copy() => (Account)MemberwiseClone();
    }

    private static ElderPlan Follow(WorldState w, Camp c, TradeGood good, bool aquatic)
    {
        var plan = Standing(w, c, good, 0, false, true);
        var intent = plan.Intent;
        intent.Livestock.UseTraction = true;
        intent.ManagedBreedingIntensity = .65;
        intent.Assignments.Clear();
        int spare = c.Population;
        void Send(string role, int people)
        {
            if (people == 0) return;
            intent.Assignments.Add(new PopulationAssignment { Role = role, Population = people });
            spare -= people;
        }
        Send("Herder", c.Population * (aquatic ? 7 : 23) / 100);
        Send("Fisher", c.Population * (aquatic ? 51 : 5) / 100);
        Send("Carpenter", c.Population * 8 / 100);
        Send("Gatherer", c.Population * 4 / 100);
        Send("Farmer", spare);
        if (!intent.Assignments.Any(j => j.Role == "Fisher")) plan.Grounds = Array.Empty<ElderForaging.GroundRequest>();
        return plan;
    }

    private static void Advance(WorldState w, Account a, TradeGood good, double ask,
        OpportunityAction opening = null, bool aquatic = false, bool native = false, int owner = 0)
    {
        var h = w.Camps.SingleOrDefault(c => c.Player == owner && c.Population > 0);
        bool first = a.days == 0;
        a.days += w.Config.TurnDays;
        if (h == null)
        {
            if (a.people != 0) throw new InvalidOperationException("Missing focal owner.");
            return;
        }
        int population = h.Population;
        var s = w.Camps.SingleOrDefault(c => c.Player == 1 && c.Population > 0);
        var plans = new Dictionary<int, ElderPlan[]>();
        var orders = new Dictionary<int, List<Order>> { [owner] = opening?.orders ?? new List<Order>() };
        if (s != null) plans[1] = new[] { Standing(w, s, good, ask, true, !first) };
        if (native) h.EconomyAutomationTurns = -1;
        else plans[owner] = new[] { opening?.plan ?? Follow(w, h, good, aquatic) };
        var prep = ElderDecision.Prepare(w, orders, plans);
        if (prep.Rejections.Count > 0 || prep.AutomatedCamps.Contains(h.Id) != native ||
            (s != null && prep.AutomatedCamps.Contains(s.Id)))
            throw new InvalidOperationException($"Different economic authority on day {a.days}.");
        var r = new TurnResolver().Resolve(w, prep);
        if (r.Duration != w.Config.TurnDays)
            throw new InvalidOperationException("Unexpected calendar change.");
        var report = ElderDecision.Receipts(prep, r, plans.Keys);
        foreach (var (player, p) in plans) Verify(p.Single(), report[player].Single());
        if (opening != null && ((int)h.CivicFocus != opening.orders[0].Target ||
            (int)h.FissionPolicy != opening.orders[1].Target || (int)h.ImmigrationPolicy != opening.orders[2].Target))
            throw new InvalidOperationException("Changed civic policy.");

        // All following information comes from closed resolutions. The
        // publication interval and the first settlement remain separate.
        HarvestCases.Flows(r, h.Id);
        var d = r.Demographics.Single(q => q.Camp == h.Id);
        a.complete += d.FoodProduced - d.SlaughterFood;
        a.local += d.TerrestrialFood + d.AnimalFood + d.FishFood;
        a.lake += d.LakeFood;
        a.marine += d.MarineFood;
        a.fish += d.FishFood;
        a.products += d.AnimalFood;
        a.slaughter += d.SlaughterFood;
        a.receipts += d.FoodReceived;
        a.consumed += d.FoodConsumed;
        a.required += d.FoodRequired;
        a.missing += Math.Max(0, d.FoodRequired - d.FoodConsumed);
        a.grazing += r.Pastures?.Where(q => q.Camp == h.Id).Sum(q => q.Forage) ?? 0;
        a.traction += r.Traction?.Where(q => q.Camp == h.Id).Sum(q => q.AnimalYears) ?? 0;
        foreach (var trade in r.Trades)
        {
            bool buyer = trade.Requester == h.Id;
            if (first || (!native && (a.days != 2 * w.Config.TurnDays ||
                Trade.Descriptor(buyer ? trade.Want : trade.Give).Curve != Trade.Descriptor(good).Curve ||
                (buyer ? trade.Give : trade.Want) != TradeGood.Wood)))
                throw new InvalidOperationException("Unexpected settlement.");
            a.received += buyer ? trade.WantQuantity : trade.GiveQuantity;
            a.paid += buyer ? trade.GiveQuantity : trade.WantQuantity;
        }
        if (r.Livestock != null)
            foreach (var t in r.Livestock)
            {
                if (t.Buyer == h.Id) a.purchase += t.Delivered;
                if (t.Seller == h.Id) a.sold += t.Delivered;
                a.payment += (t.Buyer == h.Id ? 1 : -1) * t.Payment;
            }
        foreach (var m in r.ManagedHerds.Where(q => q.Camp == h.Id))
        {
            a.newborn += m.NewbornAnimals;
            a.starved += m.StarvationDeaths;
        }
        foreach (var p in r.Production.Where(q => q.Camp == h.Id))
        {
            if (p.Good == CraftGood.WeirConstruction) a.construction += p.Output;
            if (p.Good == CraftGood.FarmTools) a.farmTools += p.Output;
        }
        a.livingDays += r.Duration;
        a.populationDays += r.Duration * population;
        a.people = w.Camps.Where(q => q.Id == h.Id).Sum(q => q.Population);
        a.stock = a.people == 0 ? 0 : h.Food;
        a.wood = a.people == 0 ? 0 : h.Inventory.Wood;
        a.animals = a.people == 0 ? 0 : w.Herds.Where(q => q.DomesticCamp == h.Id).Sum(q => q.Animals);
        a.weir = a.people == 0 ? 0 : WeirEconomy.Capacity(w, h, Sea(w, h), w.Days);
        a.dairy = h.People.HasTech(SubsistenceTechnology.Dairying) ? 1 : 0;
        a.nets = h.People.HasTech(SubsistenceTechnology.Netmaking) ? 1 : 0;
    }

    private static object Resolve(byte[] state, TradeGood good, double ask, OpportunityAction order, int owner = 0)
    {
        var w = SaveCodec.Load(state);
        var opening = new Account();
        Advance(w, opening, good, ask, order, native: order == null, owner: owner);
        byte[] next = SaveCodec.Save(w);
        Account[] FollowUp(bool aquatic, bool automatic)
        {
            var branch = SaveCodec.Load(next);
            var a = opening.Copy();
            var values = new List<Account>();
            while (a.days < End)
            {
                Advance(branch, a, good, ask, aquatic: aquatic, native: automatic, owner: owner);
                if (a.days == 2 * w.Config.TurnDays || a.days == End / 2 || a.days == End)
                    values.Add(a.Copy());
            }
            if (values.Count != 3) throw new InvalidOperationException("Did not reach the requested horizons.");
            return values.ToArray();
        }

        return new
        {
            tokens = order?.tokens, opening,
            land = FollowUp(false, false),
            water = FollowUp(true, false),
            automatic = order == null ? FollowUp(false, true) : null
        };
    }

    private static void Sample(int seed, int index, Random rng, bool audit)
    {
        bool held = seed == 83;
        var w = Make(seed, index, "fusion", rng);
        var h = Home(w);
        if (w.Config.TurnDays != 91 && w.Config.TurnDays != 182)
            throw new InvalidOperationException("Unspecified cadence.");
        double draw(double lo, double hi) => lo + rng.NextDouble() * (hi - lo);
        var species = HerdCases.Kinds[index % (held ? 8 : 3)];
        HerdCases.Bind(w, species, rng.Next(8, 69));
        double q = held ? .4 : draw(.25, .5);
        float field = (float)Math.Exp(draw(Math.Log(held ? 1 : 4), Math.Log(held ? 780 : 450)));
        float grass = rng.Next(4) == 0 ? 0 : (float)draw(12, held ? 750 : 500);
        HerdCases.SetLand(w, q, field, grass);
        // Independent openings near or far from a refinement, including
        // practiced but still unmastered villages. Preserve the work rules.
        foreach (var t in new[] { SubsistenceTechnology.Netmaking, SubsistenceTechnology.Dairying })
        {
            if (rng.Next(2) == 0) continue;
            h.People.NeolithicTechnologies.Remove(t);
            h.People.CraftExperience[t] = w.Config.Neolithic.CraftMasteryThreshold - draw(.05, rng.Next(2) == 0 ? 4 : 210);
        }
        TradeGood good = rng.Next(2) == 0 ? TradeGood.Food : TradeGood.Cloth;
        double ask = draw(.4, 2.5);
        var checkpoint = SaveCodec.Save(w);
        var view = ElderObservation.Build(SaveCodec.Load(checkpoint), 0);
        var sites = view.Candidates.Where(c => c.Family == "pasture")
            .Select(c => int.Parse(c.Target.Split(':')[1], CultureInfo.InvariantCulture))
            .Where(id => w.Map.Distance(h.Tile, id) == 2).OrderBy(x => x).ToArray();
        int site = sites[rng.Next(sites.Length)];
        var proposals = new OpportunityMenu(view, good, rng).Longer(h, site, held);
        if (audit)
        {
            var copy = SaveCodec.Load(checkpoint);
            int owner = TradeParticipation.OrdinarySlot(copy);
            var reassigned = SaveCodec.Save(copy);
            var current = ElderObservation.Build(SaveCodec.Load(reassigned), owner);
            int choice = (13 * index + 7) % proposals.Length;
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                index, species, field, grass, site, q, good, choice,
                same = JsonSerializer.Serialize(current, Json) == JsonSerializer.Serialize(view, Json),
                native = Resolve(reassigned, good, ask, null, owner),
                direct = Resolve(reassigned, good, ask, proposals[choice], owner)
            }, Json));
            return;
        }
        var native = Resolve(checkpoint, good, ask, null);
        var branches = proposals.Select(a => Resolve(checkpoint, good, ask, a)).ToArray();
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            index, species, field, grass, site, q, good, view, native, branches,
            change = false, past = Array.Empty<History>(), opposite = (object)null
        }, Json));
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 3) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        int count = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (seed is not (73 or 79 or 83) || count < 1 || count > (seed == 83 ? 32 : 48)) return 2;
        bool audit = args[0] == "--horizon-ordinary";
        if (audit && seed != 83) return 2;
        var rng = new Random(seed);
        for (int k = 0; k < 11000039; k++) rng.Next();
        for (int i = 0; i < count; i++)
        {
            Console.Error.WriteLine($"horizon {seed} {i}");
            Sample(seed, i, rng, audit);
        }
        return 0;
    }
}
