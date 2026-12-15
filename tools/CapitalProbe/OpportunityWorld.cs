using System;
using System.Collections.Generic;
using System.Linq;
using Anthropocene.Simulation;

// Lab states only. All variability is drawn before counterfactual settlement.
// The policy never receives the fixture description or supplier controls.
internal static class OpportunityWorld
{
    internal static readonly string[] Advanced = {
        NeolithicTech.Plough, NeolithicTech.Irrigation, NeolithicTech.KilnFiring,
        SubsistenceTechnology.Dairying, SubsistenceTechnology.Netmaking, WeirEconomy.Technology
    };

    internal static Camp Home(WorldState w) => w.Camps.Single(c => c.Player == 0);
    internal static Camp Peer(WorldState w) => w.Camps.Single(c => c.Player == 1);
    internal static int Sea(WorldState w, Camp c) => w.Map.Neighbor(c.Tile, 2);

    // A fishery at an actual lake mouth, following Tools/Headless/WeirChecks.
    private static void Lake(WorldState w, Camp c, int id, double capital)
    {
        var tile = w.Tiles[id];
        tile.Terrain = Terrain.Lake;
        tile.ElevationLevel = 1;
        tile.WaterBody = WaterKind.Freshwater;
        var corners = new HexCorners(w.Config.Width, w.Config.Height);
        var river = new RiverEdge
        {
            Id = 0,
            FromVertex = corners.Corner(id, 0),
            ToVertex = corners.Corner(id, 1),
            Mouth = true,
            Flow = 100,
            Width = 1,
            FromSurface = 2,
            ToSurface = 1
        };
        ulong key = HexCorners.EdgeKey(river.FromVertex, river.ToVertex);
        foreach (int i in w.Map.Radius(id, 1))
            for (int s = 0; s < 6; s++)
            {
                if (HexCorners.EdgeKey(corners.Corner(i, s), corners.Corner(i, (s + 1) % 6)) != key) continue;
                w.Tiles[i].RiverEdges ??= Enumerable.Repeat(-1, 6).ToArray();
                w.Tiles[i].RiverEdges[s] = 0;
                if (river.TileA < 0) { river.TileA = i; river.SideA = s; }
                else { river.TileB = i; river.SideB = s; }
            }
        w.Rivers.Add(river);
        w.FisherySites.Add(new FisherySite { TileId = id, OperatorCampId = c.Id, Capital = capital, LastUpdatedDays = w.Days });
    }

    // Synthetic, saved surface deposits as in Tools/Headless/ExpeditionChecks.
    private static void Minerals(WorldState w, Camp c, Random rng)
    {
        int n = w.Tiles.Length;
        const int maximum = WorldResourceState.LegacyMaximumQuantity;
        var resources = new WorldResourceState
        {
            Version = WorldResourceState.CurrentVersion,
            GenerationVersion = WorldResourceState.CurrentGenerationVersion,
            CoreGeneratorVersion = WorldState.GeneratorVersion,
            MaximumQuantity = maximum,
            SurfaceUnit = WorldResourceState.SurfaceUnitFor(maximum),
            WoodRecoveryPerYear = .05,
            DeepReserveMultiplier = 5,
            DeepMiningTechnology = "AdvancedMining",
            CatalogHash = ResourceCatalog.Hash,
            ProfileHash = GeologicalProfiles.Hash,
            ConfigurationHash = SaveCodec.ConfigurationHash(w.Config),
            Provinces = new[] { new GeologicalProvince { Id = 1, X = .5f, Y = .5f, RadiusX = .5f, RadiusY = .5f, Host = HostRock.Granite } },
            Province = Enumerable.Repeat((ushort)1, n).ToArray(),
            History = new ushort[n],
            Host = Enumerable.Repeat((byte)HostRock.Granite, n).ToArray(),
            Marine = w.Tiles.Select(t => (byte)(t.Land ? MarineSetting.Land : MarineSetting.AbyssalPlain)).ToArray(),
            Stone = new ushort[n],
            Clay = new ushort[n],
            Wood = new ushort[n],
            DeepStone = new ushort[n],
            DeepClay = new ushort[n],
            Concentrations = Enumerable.Repeat(1.0, 69).ToArray(),
            Bodies = Array.Empty<DepositBody>()
        };
        w.Resources = resources;
        foreach (var material in MaterialEconomy.Materials)
        {
            resources.AccessibleParts[(int)material] = 10000;
            var surface = material == MaterialId.Wood ? resources.Wood : material == MaterialId.Clay ? resources.Clay : resources.Stone;
            foreach (int distance in new[] { 1, 3 })
            {
                int id = w.Map.Radius(c.Tile, distance)
                    .Where(t => w.Map.Distance(t, c.Tile) == distance && w.Tiles[t].Land)
                    .OrderBy(_ => rng.Next()).First();
                surface[id] = (ushort)rng.Next(5, 1200);
                if (material == MaterialId.Wood)
                    w.Tiles[id].CurrentVegetation = w.Tiles[id].NaturalVegetationPotential = VegetationTier.High;
                w.MaterialKnowledge.Add(new MaterialKnowledge
                {
                    Society = c.SocietyId,
                    Material = material,
                    Tile = id,
                    Source = $"surface:{id}:{(int)material}",
                    ObservedBand = 3
                });
                c.People.Memory.Explored.Add(id, w.Turn);
            }
        }
    }

    internal static WorldState Make(int seed, int index, string panel, Random rng)
    {
        double U(double lo, double hi) => lo + (hi - lo) * rng.NextDouble();
        bool Coin() => rng.Next(2) == 1;
        bool scarce = panel == "frontier", complex = panel == "fusion";
        var w = HistoryCases.Root(seed, false, true, true);
        var cfg = w.Config;
        cfg.Livestock = new LivestockSettings();
        cfg.Kilns = new KilnSettings();
        cfg.Expeditions = new ExpeditionSettings();
        cfg.Weirs = new WeirSettings();
        cfg.Civic = new CivicGovernanceSettings
        {
            Enabled = true,
            SanitationEnabled = true,
            StratificationFeedbackStrength = .2,
            CooperativeInstitutionsEnabled = true
        };
        cfg.TurnDays = scarce ? (Coin() ? 60 : 273) : (Coin() ? 91 : 182);
        cfg.Validate();
        var h = Home(w);
        var s = Peer(w);
        h.Population = scarce ? (Coin() ? rng.Next(84, 110) : rng.Next(216, 280)) : rng.Next(114, 209);
        h.PlantFood = h.Population * U(3.5, 11);
        h.AnimalFood = U(0, 80);
        h.Inventory.Wood = U(12, scarce ? 36 : 110);
        h.Inventory.Stone = U(0, 52);
        h.Inventory.Clay = U(0, 55);
        h.Inventory.Pots = U(0, 25);
        h.Inventory.HousingMaterial = U(0, 26);
        h.Inventory.HandTools = U(0, 25);
        h.Inventory.Tools = U(0, scarce ? 8 : 45);
        h.Inventory.FarmTools = Coin() ? 0 : U(1, 26);
        h.Inventory.FishingTools = Coin() ? 0 : U(1, 18);
        h.Inventory.HerdingTools = Coin() ? 0 : U(1, 17);
        h.Inventory.AnimalFabric = U(0, 26);
        h.Inventory.Cloth = U(0, 60);
        h.Inventory.LightHousingUnits = U(0, 40);
        h.CivicComplexity = U(.2, .85);
        h.CivicStratification = U(-.8, .8);
        h.CivicCapital = U(0, 40);
        h.SanitationCapital = U(0, 15);
        h.People.CivicPrecedents.AddRange(CivicPrecedents.All);
        s.PlantFood = U(2200, 3900);
        s.Inventory.Cloth = U(80, 210);
        s.Inventory.Stone = U(0, 14);
        s.Inventory.HousingMaterial = s.Inventory.Pots = s.Inventory.HandTools = 140;
        s.Inventory.LightHousingUnits = s.Inventory.FarmTools = s.Inventory.Clay = 150;
        s.Technologies[(int)Technology.AnimalHusbandry] = true;
        var herd = w.Herds.Single();
        herd.Animals = rng.Next(6, 75);
        herd.Species = Coin() ? "goat" : "cattle";
        w.Herds.Add(new Herd
        {
            Id = w.NextId++,
            OwnerSociety = s.SocietyId,
            DomesticCamp = s.Id,
            Tile = s.Tile,
            Species = "cattle",
            Animals = rng.Next(12, 40)
        });
        // Fusion holds out the joint presence of all three subsistence refinements.
        h.People.NeolithicTechnologies.Clear();
        var techs = h.People.NeolithicTechnologies;
        foreach (var t in NeolithicTech.FirstTier)
            if (complex || index % 3 == 0 || Coin()) techs.Add(t);
        bool milk = complex || Coin(), nets = complex || Coin(), weir = complex || (Coin() && !(milk && nets));
        if (milk) techs.Add(SubsistenceTechnology.Dairying);
        if (nets)
        {
            if (!techs.Contains(NeolithicTech.Weaving)) techs.Add(NeolithicTech.Weaving);
            techs.Add(SubsistenceTechnology.Netmaking);
        }
        if (weir) techs.Add(WeirEconomy.Technology);
        if (techs.Contains(NeolithicTech.Carpentry) && (complex || Coin())) techs.Add(NeolithicTech.Plough);
        if (techs.Contains(NeolithicTech.Construction) && (complex || Coin())) techs.Add(NeolithicTech.Irrigation);
        if (techs.Contains(NeolithicTech.Pottery) && (complex || Coin())) techs.Add(NeolithicTech.KilnFiring);
        foreach (var t in NeolithicTech.FirstTier.Concat(Advanced).Except(techs))
            h.People.CraftExperience[t] = cfg.Neolithic.CraftMasteryThreshold - U(.05, Coin() ? 4 : 399);

        if (techs.Contains(NeolithicTech.KilnFiring) && Coin()) KilnEconomy.Commit(w, h, U(4, 50), w.Days);
        if (techs.Contains(NeolithicTech.Irrigation) && Coin())
        {
            int source = w.Map.Neighbors(h.Tile).First();
            var canal = new CanalSegment
            {
                Id = w.NextId++,
                Operator = h.Id,
                Source = source,
                From = source,
                Tile = h.Tile,
                Construction = 1,
                Throughput = cfg.Agriculture.AnnualThroughput,
                FundedYears = .1
            };
            w.Canals = new List<CanalSegment> { canal };
            w.IrrigatedFields = new List<IrrigatedField> { new IrrigatedField { Tile = h.Tile, Operator = h.Id, Endpoint = canal.Id } };
        }
        int sea = Sea(w, h);
        double mean = scarce ? U(12, 160) : Math.Exp(U(Math.Log(24), Math.Log(760)));
        double q = U(.22, .49);
        foreach (int id in w.Map.Radius(h.Tile, 3))
        {
            var tile = w.Tiles[id];
            h.People.Memory.Explored.Add(id, w.Turn);
            if (id == sea) continue;
            double cap = tile.Cultivated ? mean * U(.3, 1.8) : U(0, 540);
            double food = tile.Cultivated ? .05 * cap : U(0, .25) * cap;
            tile.PotentialFood = (float)cap;
            tile.Food = (float)food;
            if (tile.Cultivated)
            {
                tile.Cultivation = (float)(q * U(.7, 1.15));
                tile.CultivationCapital = Math.Pow(tile.Cultivation / cfg.ReferenceIntensity, 2);
            }
            for (int k = 0; k < 4; k++)
            {
                tile.Seasons[k].MaxPotentialFood = (float)cap;
                tile.Seasons[k].MaxFood = (float)food;
                if (id != h.Tile) tile.Seasons[k].Moisture = (float)U(.15, .85);
            }
        }
        if (complex || index % 2 == 0) Lake(w, h, sea, U(.3, 3));
        var water = w.Tiles[sea];
        float stock = (float)Math.Exp(U(Math.Log(6), Math.Log(1300)));
        water.Food = water.PotentialFood = stock;
        for (int k = 0; k < 4; k++)
            water.Seasons[k].MaxFood = water.Seasons[k].MaxPotentialFood = stock;
        foreach (var c in w.Camps)
        {
            c.EconomicLabor.TradeValues = OpportunityMenu.Terms(c, TradeGood.Food, 0, 0, c == s);
            c.LivestockPolicy = new LivestockPolicy { Automatic = false, Buy = false, Sell = false, UseTraction = false };
        }
        Minerals(w, h, rng);
        return w;
    }
}
