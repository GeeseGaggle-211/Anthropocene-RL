using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using Anthropocene.Simulation;

internal static class LandscapeCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    internal static bool DetailedFood;

    internal static WorldState World(int seed, WorldShape shape)
    {
        if (seed != 73 && seed != 79 && seed != 83) throw new ArgumentException("Unexpected world");
        using var stream = typeof(Scenarios).Assembly.GetManifestResourceStream("AnnualLandFoodOpeningConfig.json");
        var cfg = JsonSerializer.Deserialize<SimulationConfig>(stream, Json);
        cfg.Shape = shape;
        cfg.Width = 96;
        cfg.Height = 48;
        cfg.Players = 16;
        cfg.StartSeparation = 9;
        return new WorldGenerator().Generate(seed, cfg);
    }

    internal static TurnRecord Native(WorldState w, HashSet<int> continuing = null)
    {
        var ai = AiPlanning.Decide(w);
        // On the second decision explicitly request a new automatic economic
        // order for each focal camp that has an economy. The lagged exchange
        // and pasture handshake still sees the actual prior policy. No
        // post-resolution state rewrite or conditional retry.
        if (continuing != null)
            foreach (var c in w.Camps.Where(c => continuing.Contains(c.Id) && c.Population > 0 &&
                CultivationEconomy.EconomyEnabled(w, c)))
            {
                var orders = ai.Orders[c.Player];
                orders.RemoveAll(o => o.Entity == c.Id && !TurnPlanner.IsPolicyOrder(o.Kind));
                orders.Add(new Order(OrderKind.Economy, c.Id)
                {
                    Economy = new EconomicIntent
                    {
                        AutomationTurns = -1,
                        Pasture = new PasturePolicy(),
                        Livestock = new LivestockPolicy(),
                        Subsistence = new SubsistencePolicy { Automatic = true },
                        Expedition = new ExpeditionPolicy()
                    }
                });
            }
        var prepared = TurnPlanner.Prepare(w, ai.Orders);
        if (prepared.Rejections.Count != 0) throw new InvalidOperationException("Invalid native order");
        return new TurnResolver().Resolve(w, prepared);
    }

    internal sealed class Proposal
    {
        public List<Order> orders { get; set; }
        public ElderPlan[] plans { get; set; }
        public Dictionary<int, ElderForaging.HuntMode> hunts { get; set; }
    }

    internal sealed class Effects
    {
        public double years, food, required, consumed, closingFood, people, initial, harvest, births, deaths;
        public double land, products, fish, hunt, gather, slaughter, imports, deliveries, exports, practice, mastery;
        public double enterprise, industry, sites, starvation, welfare, requests, delivered;
        public int daughters, migrants;
        public double firstFood, firstPeople, firstYears, firstSlaughter, firstHarvest, firstRequired;
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public List<HarvestCases.Sources> sources;
    }

    internal static double People(WorldState w, HashSet<int> camps)
        => w.Camps.Where(c => camps.Contains(c.Id)).Sum(c => w.LinkedPopulation(c));

    internal static void Observe(Effects e, HashSet<int> camps, TurnRecord r, WorldState w)
    {
        if (DetailedFood)
            (e.sources ??= new List<HarvestCases.Sources>()).Add(HarvestCases.Summarize(r, camps));
        e.years += r.Duration / w.Config.DaysPerYear;
        foreach (var d in r.Demographics.Where(x => camps.Contains(x.Camp)))
        {
            e.food += d.FoodReceived;
            e.harvest += d.FoodProduced;
            e.required += d.FoodRequired;
            e.consumed += d.FoodConsumed;
            e.starvation += Math.Max(0, d.FoodRequired - d.FoodConsumed);
            e.welfare += d.QoL * d.FoodRequired;
            e.land += d.TerrestrialFood;
            e.gather += d.ForageFood + d.LakeFood + d.MarineFood;
            e.fish += d.FishFood;
            e.hunt += d.HuntFood;
            e.products += d.AnimalFood;
            e.slaughter += d.SlaughterFood;
            e.births += d.GrossBirths;
            e.deaths += d.GrossDeaths;
            e.migrants += d.Immigrated + d.Emigrated;
        }
        foreach (var t in r.Trades)
        {
            bool ask = camps.Contains(t.Requester);
            if (ask == camps.Contains(t.Responder)) continue;
            if ((ask ? t.Want : t.Give) == TradeGood.Food) e.imports += ask ? t.WantQuantity : t.GiveQuantity;
            if ((ask ? t.Give : t.Want) == TradeGood.Food) e.exports += ask ? t.GiveQuantity : t.WantQuantity;
            e.deliveries++;
        }
        e.enterprise += r.ExpeditionReports?.Where(t => camps.Contains(t.Camp)).Sum(t => t.Delivered) ?? 0;
        foreach (var x in r.Production.Where(p => camps.Contains(p.Camp)))
        {
            e.industry += x.WorkerIntervals;
            if (NeolithicProduction.IsInfrastructureGood(x.Good)) e.sites += x.WorkerIntervals;
        }
        foreach (var f in r.Fissions ?? new List<FissionReport>())
            if (camps.Contains(f.ParentCamp)) { camps.Add(f.DaughterCamp); e.daughters++; }
        e.people = People(w, camps);
        e.closingFood = w.Camps.Where(c => camps.Contains(c.Id)).Sum(c => c.Food);
    }

    internal static Effects Run(byte[] frozen, int owner, PlanningResult ai, Proposal proposed, LandscapeAudit audit = null,
        Action<TurnRecord, HashSet<int>> first = null, Func<WorldState, ElderPlan> partner = null,
        Action<TurnRecord, HashSet<int>> second = null,
        Action<WorldState, HashSet<int>, TurnRecord> inspect = null)
    {
        var w = SaveCodec.Load(frozen);
        var own = w.Camps.Where(c => c.Player == owner).ToArray();
        var camps = own.Select(c => c.Id).ToHashSet();
        var societies = own.Select(c => c.People).Distinct().ToArray();
        int Mastery() => societies.Sum(s => s.NeolithicTechnologies.Count + s.Technologies.Count(t => t));
        double Practice() => societies.Sum(s => s.CraftExperience.Values.Sum());
        int tech = Mastery();
        var skills = audit == null ? null : LandscapeAudit.Technologies(societies).ToHashSet();
        double practice = Practice();
        var result = new Effects { initial = People(w, camps) };
        var orders = ai.Orders.ToDictionary(p => p.Key, p => p.Value.Select(x => x.Copy()).ToList());
        var direct = new Dictionary<int, ElderPlan[]>();
        var controllers = new List<int>();
        if (partner != null)
        {
            if (owner == 1 || w.Camps.Count != 2) throw new InvalidOperationException("Unexpected two-town assignment");
            controllers.Add(1);
            orders[1] = new List<Order>();
            direct[1] = new[] { partner(w) };
        }
        if (proposed != null)
        {
            controllers.Add(owner);
            orders[owner] = proposed.orders;
            var parties = w.Hunters.Where(h => h.Player == owner && h.Population > 0).Select(h => h.Id).ToHashSet();
            if (proposed.orders.Any(o => !camps.Contains(o.Entity) && !parties.Contains(o.Entity)) ||
                proposed.plans.Any(p => !camps.Contains(p.Camp)) || proposed.hunts.Keys.Any(id => !parties.Contains(id)))
                throw new InvalidOperationException("Invalid owner");
            foreach (var c in own.Where(c => c.Population > 0 && CultivationEconomy.EconomyEnabled(w, c)))
                if (!proposed.plans.Any(p => p.Camp == c.Id) && !proposed.orders.Any(o => o.Entity == c.Id &&
                    (o.Kind == OrderKind.Dispatch || o.Kind == OrderKind.Move)))
                    throw new InvalidOperationException("Missing economic decision");
            direct[owner] = proposed.plans;
        }
        var p = ElderDecision.Prepare(w, orders, direct, hunts: proposed?.hunts, controlledPlayers: controllers);
        if (p.Rejections.Count > 0) throw new InvalidOperationException(string.Join(",", p.Rejections));
        var resolver = new TurnResolver();
        var record = resolver.Resolve(w, p);
        if (partner != null)
        {
            if (p.AutomatedCamps.Contains(direct[1][0].Camp)) throw new InvalidOperationException("Supplier was automated");
            OpportunityCases.Verify(direct[1][0], ElderDecision.Receipt(p, record, 1).Single());
        }
        if (audit != null)
        {
            audit.Observe(record, resolver, owner, camps);
            var learned = LandscapeAudit.Technologies(societies).Except(skills).ToArray();
            audit.Learned(learned, 1);
            skills.UnionWith(learned);
        }
        if (proposed != null)
        {
            var receipts = ElderDecision.Receipt(p, record, owner);
            if (receipts.Length != proposed.plans.Length || p.AutomatedCamps.Any(camps.Contains))
                throw new InvalidOperationException("Changed authority");
            foreach (var r in receipts)
            {
                var plan = proposed.plans.Single(q => q.Camp == r.Camp);
                OpportunityCases.Verify(plan, r);
                audit?.Direct(r, record);
                result.requests += r.Work.Length;
                result.delivered += r.Work.Count(x => x.Output > 0);
            }
        }
        first?.Invoke(record, camps);
        inspect?.Invoke(w, new HashSet<int>(camps), record);
        Observe(result, camps, record, w);
        // A common native continuation after the intervention, with its
        // physical consequences and standing schedules still in force.
        result.firstFood = result.food;
        result.firstPeople = result.people;
        result.firstYears = result.years;
        result.firstSlaughter = result.slaughter;
        result.firstHarvest = result.harvest;
        result.firstRequired = result.required;
        if (w.Camps.Count > 0)
        {
            var next = Native(w, camps);
            second?.Invoke(next, camps);
            inspect?.Invoke(w, new HashSet<int>(camps), next);
            Observe(result, camps, next, w);
        }
        if (audit != null) audit.Learned(LandscapeAudit.Technologies(societies).Except(skills), 2);
        result.mastery = Mastery() - tech;
        result.practice = Practice() - practice;
        return result;
    }

    // Evaluator only. These private facts are never sent with the public
    // decision or used to prune sites. Cross-check ElderCapital.CanFundCanal
    // against actual ceilings returned by the production resolver.
    private static object Site(WorldState w, Proposal proposal)
    {
        var plan = proposal.plans.Single();
        var x = plan.Work.Single(q => q.Good == CraftGood.CanalConstruction);
        var target = w.Tiles[x.Target];
        return new
        {
            occupied = IrrigationEconomy.Field(w, x.Target) != null,
            conflict = x.Route.Any(id => w.Tiles[id].CultivationOperator >= 0 && w.Tiles[id].CultivationOperator != plan.Camp),
            noFlow = !w.Tiles[x.Source].Seasons.Any(s => s.MaxFreshwater > 0 && s.WaterRecoveryPerDay > 0),
            wet = !target.Seasons.Any(s => s.Moisture < w.Config.Agriculture.TargetMoisture - 1e-9),
            fallow = LazyEcology.ProjectEcology(w, x.Target, w.Days).CultivationCapital <= 0
        };
    }

    private static void Search(WorldState w, int t, int limit, string mode)
    {
        var raw = SaveCodec.Save(w);
        var frozen = SaveCodec.Load(raw);
        bool query = mode == "--landscape-outlook";
        var ai = query ? null : AiPlanning.Decide(frozen);
        var roster = frozen.Camps.Where(c => c.Population > 0).Select(c => c.Player).Distinct().OrderBy(x => x).ToArray();
        if (roster.Length == 0) return;
        var options = new JsonSerializerOptions
        {
            IncludeFields = true,
            Converters = { new JsonStringEnumConverter() },
            UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
        };
        foreach (int owner in roster.Concat(roster).Skip((t * 7) % roster.Length).Take(Math.Min(limit, roster.Length)))
        {
            var view = ElderObservation.Build(frozen, owner);
            Console.WriteLine(JsonSerializer.Serialize(new { t, owner, view }, Json));
            var proposals = JsonSerializer.Deserialize<Proposal[]>(Console.ReadLine(), options);
            if (query)
            {
                // Re-query only the public production bands for archived orders.
                // Empty lists preserve the original owner sequence.
                if (proposals.Length == 0) Console.WriteLine("{\"outlook\":[]}");
                else PreviewCases.Project(raw, owner, proposals);
                continue;
            }
            if (mode == "--landscape-preview")
            {
                PreviewCases.Emit(raw, owner, proposals);
                continue;
            }
            if (mode == "--landscape-services")
            {
                Console.WriteLine(JsonSerializer.Serialize(ServiceCases.Resolve(raw, frozen, owner, ai, proposals), Json));
                continue;
            }
            var native = Run(raw, owner, ai, null);
            var labels = new List<Effects>();
            var execution = new List<Dictionary<string, int>>();
            var funding = new List<List<object>>();
            foreach (var a in proposals)
            {
                try
                {
                    var extra = mode != "--landscape" ? new LandscapeAudit() : null;
                    labels.Add(Run(raw, owner, ai, a, extra));
                    if (extra != null)
                    {
                        execution.Add(extra.Count);
                        funding.Add(extra.Funding);
                    }
                }
                catch (Exception ex) { throw new InvalidOperationException($"Turn {t}, owner {owner}, proposal {labels.Count}", ex); }
            }
            if (mode == "--landscape-routes") Console.WriteLine(JsonSerializer.Serialize(new
            {
                native,
                labels,
                execution,
                funding,
                limits = proposals.Select(q => Site(frozen, q)).ToArray()
            }, Json));
            else if (mode == "--landscape-supplies") Console.WriteLine(JsonSerializer.Serialize(new { native, labels, execution, funding }, Json));
            else if (mode is "--landscape-audit" or "--landscape-food") Console.WriteLine(JsonSerializer.Serialize(new { native, labels, execution }, Json));
            else Console.WriteLine(JsonSerializer.Serialize(new { native, labels }, Json));
        }
    }

    public static int Emit(string[] args)
    {
        if (args.Length != 4 && args.Length != 5) return 2;
        ResolutionMetrics.CaptureCraftWorkDiagnostics = args[0] is "--landscape-supplies" or "--landscape-routes";
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        var w = World(seed, Enum.Parse<WorldShape>(args[2]));
        int[] steps = args[3].Split(',').Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        for (int t = 0; t <= steps.Max(); t++)
        {
            if (args.Length == 5)
            {
                if (steps.Contains(t)) Search(w, t, int.Parse(args[4], CultureInfo.InvariantCulture), args[0]);
                if (t < steps.Max()) Native(w);
                continue;
            }
            var players = w.Camps.Where(c => c.Population > 0).Select(c => c.Player).Distinct().OrderBy(x => x).ToArray();
            if (players.Length == 0) break;
            var index = new PlanningIndex(w);
            var views = players.Select(p => ElderObservation.Build(w, p, index)).ToArray();
            var support = views.SelectMany(v => v.Candidates).GroupBy(c => c.Family).ToDictionary(g => g.Key, g => g.Count());
            var tech = views.SelectMany(v => v.Entities).Where(e => e.Kind == ElderEntityKind.Technology &&
                e.Fields.Any(f => f.Name == "mastered" && f.Value > 0)).GroupBy(e => e.Concept).ToDictionary(g => g.Key, g => g.Count());
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                t,
                w.Turn,
                years = w.Days / w.Config.DaysPerYear,
                duration = w.Config.TurnDays,
                alive = players.Length,
                camps = w.Camps.Count,
                population = w.Camps.Sum(c => c.Population),
                parties = w.Hunters.Count,
                support,
                tech
            }, Json));
            Native(w);
        }
        return 0;
    }
}
