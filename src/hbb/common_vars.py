from __future__ import annotations

DATA_SAMPLES = ["JetMET", "Muon", "ParkingHH", "ParkingSingleMuon", "ParkingVBF"]

LUMI = {
    "2022": 7980.5,
    "2022EE": 26671.6,
    "2023": 18084.4,
    "2023BPix": 9692.1,
    "2024": 108960.0,
    # 2025/2026: preliminary, brilcalc without normtag (online lumi), PPD Run3 summary tables
    "2025": 110374.7,  # eras C-G (21.56 + 25.82 + 14.05 + 26.69 + 22.25 fb-1)
    "2026": 25310.0,  # eras B + D (15.28 + 10.03 fb-1); era C (low PU / special runs) excluded
    "2022-2023": 62428.6,
    "2022-2024": 171388.6,
    "2025-2026": 135684.7,
    "2022-2026": 307073.3,
}

norm_preserving_weights = ["genweight", "pileup", "ISRPartonShower", "FSRPartonShower"]

data_key = "data"
