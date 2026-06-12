import pandas as pd

df1 = pd.read_csv('c1.csv')
df2 = pd.read_csv('submission_improved_sucknuts (1).csv')
# df2 = pd.read_csv('c2.csv')
are_identical = df1.equals(df2)
print("Identical:", are_identical)