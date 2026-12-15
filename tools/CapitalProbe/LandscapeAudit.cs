using System;
using System.Collections.Generic;
using System.Linq;
using Anthropocene.Simulation;

// Outcome-only path. The proposal process has already closed before any
// instrumented resolution runs. Never feed these counters back as inputs.
internal sealed class LandscapeAudit
{
    public readonly Dictionary<string, int> Count = new Dictionary<string, int>();
    internal readonly List<object> Funding = new List<object>();
    private void Add(string name, bool condition = true)
    {
        if (condition) Count[name] = Count.GetValueOrDefault(name) + 1;
    }

    internal static IEnumerable<string> Technologies(IEnumerable<Society> societies)
        => societies.SelectMany(s => s.NeolithicTechnologies.Concat(Enum.GetValues<Technology>()
            .Where(t => t != Technology.None && s.Technologies[(int)t]).Select(t => t.ToString())));

    internal void Learned(IEnumerable<string> gained, int turn)
    {
        foreach (var skill in gained) Add($"learned{turn}/{skill}");
    }

    internal void Direct(ElderReceipt r, TurnRecord record)
    {
        Add("accepted/plan");
        foreach (var staff in r.Accepted.Assignments)
            Add($"assigned/{staff.Role}", staff.Population > 0);
        foreach (var x in r.Work)
        {
            if (ResolutionMetrics.CaptureCraftWorkDiagnostics)
            {
                var attempts = record.ProductionLimits.Where(t => t.Camp == r.Camp && t.Good == x.Good)
                    .Select(t => new
                    {
                        t.Role,
                        t.Requested,
                        t.LaborToolLimit,
                        t.MaterialLimit,
                        t.FoodLimit,
                        t.DependencyLimit,
                        t.StorageLimit
                    }).ToArray();
                Funding.Add(new { r.Camp, Good = x.Good.ToString(), x.Requested, x.Ceiling, x.Output, x.ExportOutput, x.WorkerIntervals, attempts });
            }
            Add($"requested/{x.Good}", x.Requested > 0);
            Add($"work/{x.Good}/{x.Status}");
            Add($"made/{x.Good}", x.Output > 0);
        }
        foreach (var x in r.Extraction) Add($"extracted/{x.Material}", x.Amount > 0);
    }

    internal void Observe(TurnRecord r, TurnResolver resolver, int owner, HashSet<int> camps)
    {
        foreach (var x in resolver.LastHunts.Where(x => x.Player == owner))
        {
            Add($"hunt/{x.Mode}/{x.Status}");
            Add("harvest/hunt", x.Food > 0);
        }
        foreach (var x in resolver.LastFishing.Where(x => x.Player == owner))
        {
            Add("ground/assigned", x.AssignedFisherYears > 0);
            Add("ground/tools", x.CoveredHarvestYears > 0);
            Add("ground/capital", x.CapitalWorkerYears > 0);
            Add("harvest/fishing", x.Food > 0);
        }
        foreach (var x in r.ManagedHerds.Where(x => camps.Contains(x.Camp)))
        {
            Add("herd/managed", x.StartingAnimals > 0);
            Add("herd/herding_tool", x.CoveredHerderYears > 0);
            Add("herd/dairy", x.DairyFood > 0);
            Add("herd/slaughter", x.Slaughtered > 0);
            Add("herd/birth", x.NewbornAnimals > 0);
        }
        foreach (var x in r.Trades) Add("trade/external", camps.Contains(x.Requester) != camps.Contains(x.Responder));
        foreach (var x in r.Pastures ?? new List<PastureReport>())
            if (camps.Contains(x.Camp))
            {
                Add($"pasture/{x.Status}");
                Add("pasture/used", x.Forage > 0);
            }
        foreach (var x in r.Livestock ?? new List<LivestockReceipt>())
        {
            if (camps.Contains(x.Buyer)) Add($"purchase/{x.Status}");
            Add("herd/acquired", camps.Contains(x.Buyer) && x.Delivered > 0);
            Add("herd/sold", camps.Contains(x.Seller) && x.Delivered > 0);
        }
        foreach (var x in r.Traction ?? new List<TractionReceipt>())
            Add("herd/traction", camps.Contains(x.Camp) && x.AnimalYears > 0);
        foreach (var x in r.IrrigationWater ?? new List<IrrigationWaterReceipt>())
            Add("irrigation/delivery", camps.Contains(x.Operator) && x.Delivery > 0);
        foreach (var x in r.CivicReports ?? new List<CivicTurnReport>())
            if (camps.Contains(x.Camp))
            {
                Add("civic/covered", x.CivicCoverage > 0);
                Add("civic/sanitation", x.SanitationCoverage > 0);
            }
        foreach (var x in r.SubsistenceReceipts ?? new List<SubsistenceReceipt>())
            if (camps.Contains(x.Visitor)) Add($"claim/{x.Resource}", x.Realized > 0);
        foreach (var x in r.ExpeditionReports ?? new List<ExpeditionReport>())
            if (camps.Contains(x.Camp))
            {
                Add($"expedition/{x.Status}");
                Add($"delivered/{x.Material}", x.Delivered > 0);
            }
        foreach (var x in r.Fissions ?? new List<FissionReport>()) Add("fission", camps.Contains(x.ParentCamp));
    }
}
