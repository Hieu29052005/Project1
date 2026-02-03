import pandas as pd

# 1. Load dữ liệu (giả sử tên file là bitcoin_data.csv)
df = pd.read_csv('btc_yahoo_history.csv')

# 2. Chuyển cột Date sang định dạng datetime (Rất quan trọng để sort đúng)
df['Date'] = pd.to_datetime(df['Date'])

# 3. Sort dữ liệu: Cũ nhất lên đầu (Ascending)
df = df.sort_values(by='Date', ascending=True)

df_final = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

df_final.to_csv('btc.csv', index=False)