import numpy as np
import pandas as pd
from pathlib import Path
from astropy.time import Time
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.optimize import minimize
from skyfield.api import load, wgs84

# my input excel file from stacking code
EXCEL_FILE = Path(r"C:\Users\orang\OneDrive - University of Warwick\Desktop\Satellite Images\satellite_positions_29486.xlsx")

# loading all of the data from the spreadsheet
df = pd.read_excel(EXCEL_FILE)
times = Time(list(df["time_pred_utc"]), format="isot", scale="utc")
meas = SkyCoord(ra=df["ra_meas_deg"].to_numpy() * u.deg,
                dec=df["dec_meas_deg"].to_numpy() * u.deg)          # measured directions
sat_xyz = df[["sat_x_km", "sat_y_km", "sat_z_km"]].to_numpy().T     # satellite positions, shape (3, N)

ts = load.timescale()
t_sf = ts.from_astropy(times)

# This function just calculate the vector direction to the satellite
# from the trial observer location which is varied
def predict(lat, lon, elev_km):
    observer_xyz = wgs84.latlon(lat, lon, elevation_m=elev_km * 1000).at(t_sf).position.km
    v = sat_xyz - observer_xyz                                       # observer -> satellite
    return SkyCoord(x=v[0] * u.km, y=v[1] * u.km, z=v[2] * u.km,
                    representation_type="cartesian")

# This function defines the score that each measurement gives using mean squared sky seperation
def cost(params):
    lat, lon, elev_km = params
    sep = meas.separation(predict(lat, lon, elev_km)).arcsec
    return np.mean(sep**2)

# A random variable input starting point to give an initial guess
start = ([50, 0, 0.0])      # (lat deg, lon deg, elevation km)
print(f"Start:  lat {start[0]:.4f}  lon {start[1]:.4f}  elev {start[2]*1000:.0f} m"
      f"   RMS error {np.sqrt(cost(start)):.2f} arcsec")

# defines the first steps: 0.1 deg lat, 0.1 deg lon, 100m elevation
steps = np.diag([0.1, 0.1, 0.1])
#
result = minimize(cost, start, method="Nelder-Mead",
                  options={"initial_simplex": np.vstack([start, start + steps])})

lat_fit, lon_fit, elev_fit = result.x
print(f"Fitted: lat {lat_fit:.4f}  lon {lon_fit:.4f}  elev {elev_fit*1000:.0f} m   "
      f"RMS error {np.sqrt(result.fun):.2f} arcsec")

# How far is this from google maps coordinates?
true_lat, true_lon, true_elev_m = 52.3769, -1.5672, 94.0
print(f"Latitude difference:  {lat_fit - true_lat:+.4f} deg")
print(f"Longitude difference: {lon_fit - true_lon:+.4f} deg")
print(f"Elevation difference: {elev_fit*1000 - true_elev_m:+.0f} m")