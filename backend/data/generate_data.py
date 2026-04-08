import pandas as pd
import numpy as np
import os

np.random.seed(42)

states = [
    "Uttar Pradesh", "Maharashtra", "Madhya Pradesh", "Rajasthan", "Bihar",
    "West Bengal", "Karnataka", "Andhra Pradesh", "Tamil Nadu", "Gujarat",
    "Telangana", "Odisha", "Chhattisgarh", "Jharkhand", "Delhi",
    "Haryana", "Punjab", "Uttarakhand", "Himachal Pradesh", "Assam"
]

crime_types = [
    "Murder", "Robbery", "Kidnapping", "Rape", "Burglary",
    "Theft", "Dacoity", "Riots", "Cheating", "Dowry Death",
    "Cybercrime", "Drug Offences", "Human Trafficking", "Counterfeiting"
]

state_coords = {
    "Uttar Pradesh": (26.85, 80.91), "Maharashtra": (19.75, 75.71),
    "Madhya Pradesh": (22.97, 78.65), "Rajasthan": (27.02, 74.21),
    "Bihar": (25.09, 85.31), "West Bengal": (22.98, 87.85),
    "Karnataka": (15.31, 75.71), "Andhra Pradesh": (15.91, 79.73),
    "Tamil Nadu": (11.12, 78.65), "Gujarat": (22.25, 71.19),
    "Telangana": (17.36, 78.47), "Odisha": (20.94, 85.09),
    "Chhattisgarh": (21.27, 81.86), "Jharkhand": (23.61, 85.27),
    "Delhi": (28.70, 77.10), "Haryana": (29.05, 76.09),
    "Punjab": (31.14, 75.34), "Uttarakhand": (30.06, 79.54),
    "Himachal Pradesh": (31.10, 77.17), "Assam": (26.20, 92.93)
}

state_crime_rate = {
    "Uttar Pradesh": 1.5, "Maharashtra": 1.3, "Madhya Pradesh": 1.4,
    "Rajasthan": 1.2, "Bihar": 1.3, "West Bengal": 1.0,
    "Karnataka": 0.9, "Andhra Pradesh": 0.8, "Tamil Nadu": 0.7,
    "Gujarat": 0.6, "Telangana": 0.9, "Odisha": 0.8,
    "Chhattisgarh": 1.1, "Jharkhand": 1.2, "Delhi": 1.6,
    "Haryana": 1.1, "Punjab": 1.0, "Uttarakhand": 0.7,
    "Himachal Pradesh": 0.5, "Assam": 1.0
}

records = []
for year in range(2015, 2024):
    for state in states:
        lat, lon = state_coords[state]
        rate = state_crime_rate[state]
        for crime in crime_types:
            base = np.random.randint(100, 3000)
            count = int(base * rate * (1 + 0.05 * (year - 2015)) * np.random.uniform(0.85, 1.15))
            month = np.random.randint(1, 13)
            records.append({
                "year": year,
                "month": month,
                "state": state,
                "crime_type": crime,
                "crime_count": count,
                "latitude": lat + np.random.uniform(-1.5, 1.5),
                "longitude": lon + np.random.uniform(-1.5, 1.5),
                "population_lakh": np.random.randint(50, 2500),
                "urban_rural": np.random.choice(["Urban", "Rural", "Semi-Urban"], p=[0.5, 0.3, 0.2]),
                "police_stations": np.random.randint(50, 1500),
                "literacy_rate": np.random.uniform(55, 95),
                "unemployment_rate": np.random.uniform(3, 20),
                "poverty_index": np.random.uniform(0.1, 0.6),
            })

df = pd.DataFrame(records)
out = os.path.join(os.path.dirname(__file__), "ncrb_india_crime.csv")
df.to_csv(out, index=False)
print(f"Generated {len(df)} records -> {out}")
