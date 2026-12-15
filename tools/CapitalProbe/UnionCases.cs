using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using Anthropocene.Simulation;
using static OpportunityWorld;

// The same full manual order, settlement and receipt path as on the generated
// maps. Only the initial conditions and a second village's proposal differ.
internal static class UnionCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private static readonly JsonSerializerOptions Request = new()
    {
        IncludeFields = true, Converters = { new JsonStringEnumConverter() },
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
    };

    // AnimalFabric and Cloth share one price. The domestic payment good is wood.
    private static readonly TradeGood[] Goods = Enum.GetValues<TradeGood>()
        .Where(x => x != TradeGood.AnimalFabric && x != TradeGood.Wood).ToArray();

    internal static void Endow(WorldState w, string species, Random rng, bool held)
    {
        var h = Home(w);
        var s = Peer(w);
        HerdCases.Bind(w, species, rng.Next(8, 65));
        double draw(double lo, double hi) => lo + rng.NextDouble() * (hi - lo);
        float crop = (float)Math.Exp(draw(Math.Log(held ? 1 : 5), Math.Log(held ? 720 : 420)));
        float pasture = rng.Next(4) == 0 ? 0 : (float)draw(15, held ? 780 : 530);
        HerdCases.SetLand(w, held ? .4 : draw(.24, .49), crop, pasture);

        // The peer may supply any priced good and can use incoming wood.
        s.Inventory.Stone = rng.Next(25, 81);
        s.Inventory.Wood = rng.Next(0, 12);
        // Start with a visible incumbent allocation, including some towns
        // with concentrated labor. The agent can replace every assignment.
        var roles = new[] { "Farmer", "Herder", "Fisher", "Gatherer" };
        var weights = roles.Select(_ => rng.Next(1, 31)).ToArray();
        if (rng.Next(3) != 0) weights[rng.Next(roles.Length)] += rng.Next(45, 120);
        h.Workforce.Assignments.Clear();
        int left = h.Population;
        for (int j = 0; j < roles.Length; j++)
        {
            int people = j == roles.Length - 1 ? left : h.Population * weights[j] / weights.Sum();
            if (people > 0) h.Workforce.Assignments.Add(new PopulationAssignment { Role = roles[j], Population = people });
            left -= people;
        }
        if (left != 0) throw new InvalidOperationException("Bad workforce endowment.");
    }

    private static void Sample(int seed, int index, Random rng, bool zero, bool cross, bool preview, bool outlook)
    {
        bool held = seed == 83;
        string panel = !held || index % 3 == 0 ? "mix" : index % 3 == 1 ? "fusion" : "frontier";
        var source = Make(seed, index, panel, rng);
        string species = HerdCases.Kinds[(index / 3) % (held ? 8 : 6)];
        Endow(source, species, rng, held);
        var good = Goods[(index / 3 + index % 3 + (seed == 79 ? 4 : 0)) % Goods.Length];
        double ask = .4 + 2 * rng.NextDouble();
        int owner = zero ? 0 : TradeParticipation.OrdinarySlot(source);
        Query(source, owner, index, panel, species, good, new[] { ask }, cross: cross, preview: preview, outlook: outlook);
    }

    internal static void Query(WorldState world, int owner, int index, string panel, string species, TradeGood good,
        double[] asks, bool viewsOnly = false, bool cross = false, bool reserves = false, bool preview = false,
        bool relief = false, bool outlook = false)
    {
        var raw = SaveCodec.Save(world);
        var view = ElderObservation.Build(SaveCodec.Load(raw), owner);
        Console.WriteLine(JsonSerializer.Serialize(new { t = index, owner, view }, Json));
        if (viewsOnly) return;
        var proposals = JsonSerializer.Deserialize<LandscapeCases.Proposal[]>(Console.ReadLine(), Request);
        if (proposals == null || proposals.Length == 0) throw new InvalidOperationException("Missing catalog");
        if (outlook)
        {
            PreviewCases.Project(raw, owner, proposals);
            return;
        }
        if (relief)
        {
            PreviewCases.Project(raw, owner, proposals);
            if (good != TradeGood.Food || asks.Length != 2) throw new InvalidOperationException("Missing food cases");
            foreach (var ask in asks) Console.WriteLine(JsonSerializer.Serialize(
                FoodRiskCases.Relief(raw, owner, ask, proposals), Json));
            return;
        }
        if (preview)
        {
            PreviewCases.Emit(raw, owner, proposals,
                w => OpportunityCases.Standing(w, Peer(w), good, asks.Single(), true, false));
            return;
        }
        if (reserves)
        {
            if (good != TradeGood.Food || cross) throw new InvalidOperationException("Expected food suppliers");
            foreach (var ask in asks) Console.WriteLine(JsonSerializer.Serialize(
                FoodRiskCases.Extend(raw, owner, ask, proposals), Json));
            return;
        }
        foreach (var g in cross ? Goods : new[] { good })
            foreach (var ask in asks) Settle(raw, owner, index, panel, species, g, ask, proposals);
    }

    private static void Settle(byte[] raw, int owner, int index, string panel, string species, TradeGood good,
        double ask, LandscapeCases.Proposal[] proposals)
    {
        var ai = AiPlanning.Decide(SaveCodec.Load(raw));
        ElderPlan Partner(WorldState w) => OpportunityCases.Standing(w, Peer(w), good, ask, true, false);
        var outcomes = new List<Dictionary<string,double>>();
        var labels = new List<LandscapeCases.Effects>();
        var execution = new List<Dictionary<string,int>>();
        var funding = new List<List<object>>();
        LandscapeCases.Effects Run(LandscapeCases.Proposal a)
        {
            var tally = new Dictionary<string,double>();
            void Add(string k, double x) { if (x != 0) tally[k] = tally.GetValueOrDefault(k) + x; }
            void Capture(TurnRecord r, HashSet<int> camps, int t)
            {
                foreach (var trade in r.Trades)
                {
                    bool buyer = camps.Contains(trade.Requester);
                    if (buyer == camps.Contains(trade.Responder)) continue;
                    Add($"{t}/imports/" + (buyer ? trade.Want : trade.Give), buyer ? trade.WantQuantity : trade.GiveQuantity);
                    Add($"{t}/exports/" + (buyer ? trade.Give : trade.Want), buyer ? trade.GiveQuantity : trade.WantQuantity);
                    Add($"{t}/trades", 1);
                }
                if (r.Livestock != null)
                    foreach (var deal in r.Livestock)
                    {
                        if (camps.Contains(deal.Buyer)) Add($"{t}/buy", deal.Delivered);
                        if (camps.Contains(deal.Seller)) Add($"{t}/sell", deal.Delivered);
                    }
                foreach (var d in r.Demographics.Where(q => camps.Contains(q.Camp)))
                {
                    Add($"{t}/wild", d.ForageFood);
                    Add($"{t}/lake", d.LakeFood);
                    Add($"{t}/marine", d.MarineFood);
                    Add($"{t}/fish", d.FishFood);
                    Add($"{t}/husbandry", d.AnimalFood);
                }
                Add($"{t}/traction", r.Traction?.Where(x => camps.Contains(x.Camp)).Sum(x => x.AnimalYears) ?? 0);
            }
            var audit = new LandscapeAudit();
            var result = LandscapeCases.Run(raw, owner, ai, a, audit, (r,c) => Capture(r,c,1), Partner, (r,c) => Capture(r,c,2));
            if (result.deliveries != tally.GetValueOrDefault("2/trades") || tally.ContainsKey("1/trades"))
                throw new InvalidOperationException("Unexpected exchange date.");
            execution.Add(audit.Count);
            if (a != null && ResolutionMetrics.CaptureCraftWorkDiagnostics) funding.Add(audit.Funding);
            outcomes.Add(tally);
            return result;
        }
        var native = Run(null);
        foreach (var candidate in proposals)
        {
            try { labels.Add(Run(candidate)); }
            catch (Exception ex) { throw new InvalidOperationException($"Case {index}, choice {labels.Count}", ex); }
        }
        // The peer choice, panel and all accounting are released after settlement only.
        var result = new
        {
            panel, species, offered = good.ToString(), native, labels,
            execution = execution.Skip(1).ToArray(), nativeExecution = execution[0], outcomes
        };
        if (ResolutionMetrics.CaptureCraftWorkDiagnostics)
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                result.panel, result.species, result.offered, result.native, result.labels,
                result.execution, result.nativeExecution, result.outcomes, funding
            }, Json));
        else Console.WriteLine(JsonSerializer.Serialize(result, Json));
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 3) return 2;
        ResolutionMetrics.CaptureCraftWorkDiagnostics = args[0] == "--union-supplies";
        int seed = int.Parse(args[1], CultureInfo.InvariantCulture);
        int count = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (seed is not (73 or 79 or 83) || count < 1 || count > (seed == 83 ? 144 : 160)) return 2;
        var rng = new Random(seed);
        for (int k = 0; k < 13003447; k++) rng.Next();
        bool cross = args[0] == "--union-offers";
        if (cross && seed != 83) return 2;
        for (int i = 0; i < count; i++)
            Sample(seed, i, rng, args[0] == "--union-zero", cross, args[0] == "--union-preview", args[0] == "--union-outlook");
        return 0;
    }
}
