"""Read DMA 4 from data/InflowData.xlsx and write data/dma4.csv: one row per hour, demand in L/s.
Gaps of up to 6 hours are filled by linear interpolation; longer gaps stay empty."""
import os
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
df = pd.read_excel(f'{DATA}/InflowData.xlsx')
s = df['DMA 4 (L/s)'].set_axis(pd.to_datetime(df.iloc[:, 0], format='%d/%m/%Y %H:%M')).rename_axis('time')
s = s.groupby(level=0).mean().asfreq('h')          # clock changes: average the double hour, leave the missing hour empty
missing = s.isna()
length = missing.groupby((missing != missing.shift()).cumsum()).transform('sum')
s = s.interpolate(limit_area='inside').where(~missing | (length <= 6))
s.rename('demand').to_csv(f'{DATA}/dma4.csv')
print(len(s), 'hours, missing before and after filling:', missing.sum(), s.isna().sum())
