
import pandas as pd
df = pd.read_csv('Life Expectancy Data.csv')
df.columns = df.columns.str.strip()
print(df.columns.tolist())
