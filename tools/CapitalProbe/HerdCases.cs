using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityWorld;
using static OpportunityCases;

// All interventions are constructed against a single opening catalog.
// Explicit acceptance is checked by the two-turn opportunity runner.
internal sealed partial class OpportunityMenu
{
    internal OpportunityAction[] Husbandry(Camp home, int destination, bool held)
    {
        var opening = Basis(new[] { Pick(new[] { "HerdingTools", "FarmTools", "FishingTools", "HousingMaterial" }) }, true);
        var prices = new[] { 0d, U(.4, 1.6), held ? U(4.4, 6) : U(2.1, 4.4) };
        int crew = (int)(n * (held ? U(.22, .35) : U(.06, .22)));
        var list = new List<OpportunityAction>();

        void Add(OpportunityAction a)
        {
            foreach (double price in prices) list.Add(Quote(home, a, price, 0));
        }
        void Offer(string role, string policy = "")
        {
            var act = Assign(opening, role, crew);
            var intent = act.plan.Intent;
            var tokens = act.tokens;
            tokens.RemoveAll(t => view.Candidates[t.address].Family is "Economy" or "livestock" or "pasture");
            intent.ManagedBreedingIntensity = policy == "breed" ? 1 : .15;
            intent.HerdTargetSet = policy == "cull";
            intent.HerdTarget = intent.HerdTargetSet ? 10 : 0;
            intent.Labor.ExpansionFarmers = policy == "expand" ? crew : 0;
            var claims = intent.Subsistence;
            tokens.Add(new(Rows("Economy").Single(), new double[] {
                act.plan.Idle, intent.Labor.ExpansionFarmers, intent.ManagedBreedingIntensity,
                intent.HerdTarget, claims.FishHomePercent, claims.PastureHomePercent,
                claims.OveruseFish ? 1 : 0, claims.OverusePasture ? 1 : 0
            }));
            intent.Livestock = new LivestockPolicy
            {
                Species = "cattle",
                Automatic = false,
                TargetAnimals = 80,
                Buy = policy == "buy",
                Sell = policy == "sell",
                UseTraction = policy == "traction",
                MinimumFoodPerAnimal = 155,
                MaximumFoodPerAnimal = 205,
                MaximumSalePercent = 30
            };
            var l = intent.Livestock;
            tokens.Add(new(Rows("livestock").Single(i => Concept(i) == "cattle"), new double[] {
                l.Buy ? 1 : 0, l.Sell ? 1 : 0, l.UseTraction ? 1 : 0, l.TargetAnimals,
                l.MaximumSalePercent, l.MinimumFoodPerAnimal, l.MaximumFoodPerAnimal
            }));
            intent.Pasture = new PasturePolicy { Mode = PastureMode.Home };
            if (policy == "away")
            {
                intent.Pasture = new PasturePolicy
                {
                    Mode = PastureMode.Destination,
                    Destination = destination,
                    AwayPercent = 80,
                    AcceptPaidAccess = true,
                    MaximumFoodPerForage = .5
                };
                int target = Rows("pasture").Single(i => Id(view.Candidates[i].Target) == destination);
                tokens.Add(new(target, new double[] { 80, 1, .5 }));
            }
            Add(act);
        }
        foreach (var role in Food) Offer(role);
        Offer("Farmer", "expand");
        Offer("Farmer", "away");
        Offer("Herder", "away");
        Offer("Herder", "breed");
        Offer("Herder", "cull");
        Offer("Herder", "buy");
        Offer("Herder", "sell");
        Offer("Farmer", "traction");
        Offer("Herder", "traction");
        for (int i = 0; i < 3; i++)
        {
            var projects = work.Keys.OrderBy(_ => rng.Next()).Take(rng.Next(1, 6)).ToArray();
            Add(Assign(Basis(projects, false), "Farmer", 0));
        }
        return list.ToArray();
    }
}

internal static class HerdCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    internal static readonly string[] Kinds =
        { "goat", "antelope", "cattle", "bison", "camel", "horse", "cattle+bison", "goat+antelope" };

    private static string Key(ElderCandidate c) => JsonSerializer.Serialize(c, Json);
    internal static void Bind(WorldState w, string name, int animals)
    {
        var home = Home(w);
        var herd = w.Herds.Single(z => z.DomesticCamp == home.Id);
        var split = name.Split('+');
        herd.Species = split[0];
        herd.Animals = split.Length == 1 ? animals : animals / 2;
        if (split.Length > 1)
        {
            w.Herds.Add(new Herd
            {
                Id = w.NextId++,
                Tile = home.Tile,
                DomesticCamp = home.Id,
                OwnerSociety = home.SocietyId,
                Species = split[1],
                Animals = animals - herd.Animals,
                Capacity = herd.Capacity
            });
        }
        if (split.Any(s => !w.Config.GetSpecies(s).Domesticable)) throw new InvalidOperationException("Unsupported herd");
    }

    internal static void SetLand(WorldState w, double intensity, float field, float grass)
    {
        var h = Home(w);
        var crop = CultivationEconomy.Footprint(w, h).ToHashSet();
        foreach (int id in w.Map.Radius(h.Tile, 3))
        {
            var t = w.Tiles[id];
            if (!t.TraversableLand) continue;
            bool farm = crop.Contains(id);
            if (farm)
            {
                if (t.CultivationOperator != h.Id || !t.Cultivated)
                    throw new InvalidOperationException("Uncovered farm");
                t.Cultivation = (float)intensity;
                t.CultivationCapital = Math.Pow(t.Cultivation / w.Config.ReferenceIntensity, 2);
            }
            else if (w.Map.Distance(h.Tile, id) < 2 || t.Cultivated) continue;
            // The extra pasture has no human-edible standing food or potential
            // edible stock, and is outside the village's agricultural footprint.
            t.PotentialFood = farm ? field : grass;
            t.Food = farm ? .05f * field : 0;
            for (int k = 0; k < 4; k++)
            {
                t.Seasons[k].MaxFood = (float)t.Food;
                t.Seasons[k].MaxPotentialFood = (float)t.PotentialFood;
            }
        }
    }

    private static float[] Redistribute(WorldState w, float field, int layout)
    {
        int[] ids = CultivationEconomy.Footprint(w, Home(w));
        float[] factors = { .125f, .25f, .5f, 1f, 1.625f, 2.5f };
        if (ids.Length != factors.Length || factors.Sum() != ids.Length)
            throw new InvalidOperationException("Different farm footprint");
        if (layout == 2) Array.Reverse(factors);
        if (layout == 0) Array.Fill(factors, 1f);
        for (int j = 0; j < ids.Length; j++)
        {
            var tile = w.Tiles[ids[j]];
            tile.PotentialFood = field * factors[j];
            tile.Food = .05f * (float)tile.PotentialFood;
            for (int season = 0; season < 4; season++)
            {
                tile.Seasons[season].MaxFood = (float)tile.Food;
                tile.Seasons[season].MaxPotentialFood = (float)tile.PotentialFood;
            }
        }
        return ids.Select(id => (float)w.Tiles[id].PotentialFood).ToArray();
    }

    private static void Sample(int seed, int i, Random rng, bool withFood, bool gradient, bool audit, bool forecast, bool uneven, bool nearby)
    {
        bool held = seed == 83;
        var world = Make(seed, i, "fusion", rng);
        var h = Home(world);
        int animals = new[] { 8, 18, 34, 56, 74 }[rng.Next(5)];
        // Include both equipped and unequipped openings, with fixed
        // draw across every animal, soil and pasture counterfactual.
        if (rng.Next(2) != 0) h.Inventory.FarmTools = rng.Next(1, 26);
        if (rng.Next(2) == 0) h.Inventory.HerdingTools = rng.Next(1, 14);
        if (rng.Next(2) == 0) h.People.NeolithicTechnologies.Remove(SubsistenceTechnology.Netmaking);
        if (rng.Next(2) == 0)
        {
            int tile = Sea(world, h);
            world.Weirs ??= new Dictionary<int, WeirSite>();
            world.Weirs[tile] = new WeirSite { Tile = tile, Camp = h.Id, Capacity = .6, LastUpdatedDays = world.Days };
        }
        double q = held ? .4 : .22 + .30 * rng.NextDouble();
        var fields = held ? new[] { 4f, 540f } : new[] { (float)Math.Exp(rng.NextDouble() * Math.Log(750)) };
        var forage = held ? new[] { 0f, 580f } : new[] { rng.Next(2) == 1 ? 0f : (float)Math.Exp(rng.NextDouble() * Math.Log(720)) };
        var speciesPanel = Kinds.Take(held ? 8 : 3).ToArray();
        if (forecast && !held)
        {
            // Half a period in log space. Do not move the random stream,
            // worker assignments, offers or equipment on the paired draw.
            double half = Math.Sqrt(750);
            float f = fields[0];
            fields = new[] { f, (float)(f < half ? f * half : f / half) };
            if (nearby)
            {
                // Toggle the final bit of the log bin, using the original
                // member for both to avoid different rounding at the edges.
                int bin = Math.Clamp((int)Math.Floor(16 * Math.Log(f) / Math.Log(750)), 0, 15);
                double factor = Math.Pow(750, (bin % 2 == 0 ? 1 : -1) / 16.0);
                fields = fields.Select(x => (float)(x * factor)).ToArray();
            }
        }
        if (gradient)
        {
            if (world.Config.ReferenceIntensity != q)
                throw new InvalidOperationException("Crossover needs the reference intensity");
            fields = new[] { 20f, 50f, 90f, 130f, 180f, 240f, 330f, 490f };
            forage = new[] { 20f, 620f };
            // Every species panel occurs in eight starts, four per import good.
            int j = i / 2 % Kinds.Length;
            speciesPanel = new[] { Kinds[j], Kinds[(j + 3) % Kinds.Length] };
            if (uneven)
            {
                fields = new[] { 208f, 256f, 320f };
                forage = new[] { i / 2 % 2 == 0 ? 20f : 620f };
            }
        }
        TradeGood good = i % 2 == 0 ? TradeGood.Food : TradeGood.Cloth;
        double ask = .4 + 2 * rng.NextDouble();
        var saved = SaveCodec.Save(world);
        var basis = ElderObservation.Build(SaveCodec.Load(saved), 0);
        var sites = basis.Candidates.Where(c => c.Family == "pasture")
            .Select(c => int.Parse(c.Target.Split(':')[1], CultureInfo.InvariantCulture))
            .Where(id => world.Map.Distance(h.Tile, id) == 2).OrderBy(x => x).ToArray();
        int site = sites[rng.Next(sites.Length)];
        var proposals = new OpportunityMenu(basis, good, rng).Husbandry(h, site, held);
        var rules = world.Config.Species.OrderBy(s => s.Id, StringComparer.Ordinal).Select(s => new
        {
            name = s.Id,
            milk = SubsistenceTechnology.DairySpecies(s.Id),
            draft = s.Id == "cattle",
            forage = s.FoodConsumption,
            water = s.FreshwaterConsumption,
            carcass = s.FoodYield,
            growth = s.GrowthRate
        }).ToArray();
        int cell = 0;
        for (int layout = 0; layout < (uneven ? 3 : 1); layout++)
        foreach (float field in fields)
            foreach (float grass in forage)
                foreach (string species in speciesPanel)
                    foreach (bool dairy in new[] { false, true })
                    {
                        var w = SaveCodec.Load(saved);
                        Bind(w, species, animals);
                        SetLand(w, q, field, grass);
                        var potential = uneven ? Redistribute(w, field, layout) : null;
                        if (!dairy && !Home(w).People.NeolithicTechnologies.Remove(SubsistenceTechnology.Dairying))
                            throw new InvalidOperationException("Missing opening dairying");
                        int slot = uneven ? TradeParticipation.OrdinarySlot(w) : 0;
                        var checkpoint = SaveCodec.Save(w);
                        var view = ElderObservation.Build(SaveCodec.Load(checkpoint), slot);
                        if (audit)
                        {
                            var copy = SaveCodec.Load(checkpoint);
                            int owner = TradeParticipation.OrdinarySlot(copy);
                            var reassigned = SaveCodec.Save(copy);
                            var current = ElderObservation.Build(SaveCodec.Load(reassigned), owner);
                            int choice = (i * 7 + cell++ * 13 + 3) % proposals.Length;
                            object Evaluate(OpportunityAction order)
                            {
                                var periods = new List<object>();
                                var y = Period(SaveCodec.Load(reassigned), good, ask, order, native: order == null,
                                    observeTurn: (step, r) => periods.Add(HarvestCases.Flows(r, h.Id)), owner: owner);
                                return new { y, periods };
                            }
                            Console.WriteLine(JsonSerializer.Serialize(new
                            {
                                index = i, species, dairy, field, grass, q, site, good, choice,
                                same = JsonSerializer.Serialize(view, Json) == JsonSerializer.Serialize(current, Json),
                                automatic = Evaluate(null),
                                direct = Evaluate(proposals[choice])
                            }, Json));
                            continue;
                        }
                        var handles = Enumerable.Range(0, view.Candidates.Length).ToDictionary(j => Key(view.Candidates[j]));
                        OpportunityToken[] Rebind(OpportunityAction a) => a.tokens.Select(t =>
                            new OpportunityToken(handles[Key(basis.Candidates[t.address])], t.x)).ToArray();
                        if (forecast)
                        {
                            // Publish the public question and the ordinary outlook
                            // before touching the resolver. The grid already has labels.
                            var detached = SaveCodec.Load(checkpoint);
                            var index = new PlanningIndex(detached);
                            var offers = proposals.Select(a => new
                            {
                                tokens = Rebind(a),
                                estimate = ServiceCases.Estimate(detached, slot, a.plan, index)
                            }).ToArray();
                            Console.WriteLine(JsonSerializer.Serialize(new { view, good, offers }, Json));
                            if (held && !uneven) continue;
                        }
                        // Re-run exactly the same worlds and orders. The extra
                        // accounting is derived from resolved turn records only.
                        var flows = withFood ? new object[proposals.Length + 1, 2] : null;
                        void Record(int row, int step, TurnRecord r)
                        {
                            if (withFood) flows[row, step] = HarvestCases.Flows(r, h.Id);
                        }
                        var native = Period(SaveCodec.Load(checkpoint), good, ask, native: true,
                            observeTurn: (step, r) => Record(0, step, r), owner: slot);
                        object opening = null;
                        if (uneven)
                        {
                            var baseline = new List<object>();
                            var y = Period(SaveCodec.Load(checkpoint), good, ask, native: true,
                                observeTurn: (_, r) => baseline.Add(HarvestCases.Flows(r, h.Id)),
                                owner: slot, nativeOpeningOnly: true);
                            opening = new { y, periods = baseline };
                        }
                        var branches = proposals.Select((a, position) =>
                        {
                            var tokens = Rebind(a);
                            double newborn = 0, losses = 0, firstProducts = 0, firstLand = 0;
                            void Observe(int step, TurnRecord r)
                            {
                                Record(position + 1, step, r);
                                foreach (var z in r.ManagedHerds.Where(z => z.Camp == h.Id))
                                {
                                    newborn += z.NewbornAnimals;
                                    losses += z.StarvationDeaths;
                                }
                                if (step == 0)
                                {
                                    var d = r.Demographics.Single(z => z.Camp == h.Id);
                                    firstProducts = d.AnimalFood;
                                    firstLand = d.TerrestrialFood;
                                }
                            }
                            var y = Period(SaveCodec.Load(checkpoint), good, ask, a, observeTurn: Observe, owner: slot);
                            return new { tokens, y, first = y.firstLocal, firstProducts, firstLand, newborn, losses };
                        }).ToArray();
                        var source = new
                        {
                            index = i,
                            species,
                            dairy,
                            field,
                            grass,
                            rules,
                            site,
                            q,
                            good,
                            view,
                            native,
                            branches,
                            change = false,
                            past = Array.Empty<History>(),
                            opposite = (object)null
                        };
                        object row = source;
                        if (withFood)
                        {
                            if (flows.Cast<object>().Any(f => f == null))
                                throw new InvalidOperationException("Missing resolution.");
                            var periods = Enumerable.Range(0, proposals.Length + 1)
                                .Select(j => new[] { flows[j, 0], flows[j, 1] }).ToArray();
                            row = new { source, periods };
                            if (uneven) row = new { source, periods, layout, potential, opening, slot };
                        }
                        Console.WriteLine(JsonSerializer.Serialize(row, Json));
                    }
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 3) return 2;
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        int n = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (seed is not (73 or 79 or 83) || n < 1 || n > (seed == 83 ? 32 : 64)) return 2;
        bool nearby = args[0] == "--field-neighbors";
        bool uneven = args[0] is "--uneven-fields" or "--field-transfer";
        if (uneven && n > 16) return 2;
        bool gradient = uneven || args[0] is "--herd-gradient" or "--gradient-ordinary" or "--gradient-forecast";
        bool forecast = uneven || nearby || args[0] is "--herd-forecast" or "--gradient-forecast";
        bool audit = args[0] is "--herd-ordinary" or "--gradient-ordinary";
        if (((gradient || audit) && seed != 83) || (forecast && !gradient && seed == 83)) return 2;
        var rng = new Random(seed);
        int skip = args[0] == "--field-transfer" ? 27687427 : uneven ? 19315213 : gradient ? 8034253 : 6000143;
        for (int k = 0; k < skip; k++) rng.Next();
        for (int i = 0; i < n; i++)
            Sample(seed, i, rng, gradient || forecast || args[0] == "--herd-food", gradient, audit, forecast, uneven, nearby);
        return 0;
    }
}
