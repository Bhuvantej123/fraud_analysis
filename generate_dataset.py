import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

N = 5000
N_CUSTOMERS = 200

TRANSACTION_TYPES = ['TRANSFER', 'CASH_OUT', 'PAYMENT', 'DEPOSIT', 'DEBIT']
LOCATIONS = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad', 'Pune', 'Kolkata', 'Ahmedabad']
MERCHANTS = ['Amazon', 'Flipkart', 'Swiggy', 'Zomato', 'BigBazaar', 'Reliance', 'DMart', 'Myntra', 'BookMyShow', 'MakeMyTrip']
DAYS = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

start_date = datetime(2024, 1, 1)
hour_weights = [1,1,1,1,1,2,3,5,7,8,8,7,6,6,7,8,9,9,8,7,6,5,3,2]

data = []

for i in range(N):
    customer_id = f"CUST{random.randint(1, N_CUSTOMERS):04d}"
    days_offset = random.randint(0, 364)
    hour = random.choices(range(24), weights=hour_weights)[0]
    minute = random.randint(0, 59)
    txn_dt = start_date + timedelta(days=days_offset, hours=hour, minutes=minute)

    t_type = random.choices(TRANSACTION_TYPES, weights=[25, 20, 30, 15, 10])[0]

    # Generate base amount by type
    if t_type == 'DEPOSIT':
        amount = abs(np.random.normal(20000, 10000))
    elif t_type == 'TRANSFER':
        amount = abs(np.random.normal(15000, 8000))
    elif t_type == 'CASH_OUT':
        amount = abs(np.random.normal(8000, 5000))
    else:
        amount = abs(np.random.normal(3000, 2000))

    amount = max(100, round(amount, 2))

    is_fraud = 0

    # Fraud rules
    if amount > 80000 and random.random() < 0.7:
        is_fraud = 1
    if hour in [1, 2, 3, 4] and t_type in ['TRANSFER', 'CASH_OUT'] and random.random() < 0.4:
        is_fraud = 1
        amount = round(amount * random.uniform(1.5, 4), 2)
    if random.random() < 0.05:
        is_fraud = 1
        if t_type in ['TRANSFER', 'CASH_OUT']:
            amount = round(amount * random.uniform(2, 5), 2)

    balance_before = round(abs(np.random.normal(50000, 25000)), 2)
    balance_after = round(balance_before + amount if t_type == 'DEPOSIT' else balance_before - amount, 2)

    data.append({
        'transaction_id': f"TXN{i+1:06d}",
        'customer_id': customer_id,
        'transaction_date': txn_dt.strftime('%Y-%m-%d'),
        'hour': hour,
        'day_of_week': txn_dt.strftime('%A'),
        'month': txn_dt.month,
        'amount': amount,
        'transaction_type': t_type,
        'merchant': random.choice(MERCHANTS) if t_type == 'PAYMENT' else 'N/A',
        'location': random.choice(LOCATIONS),
        'age': random.randint(18, 75),
        'gender': random.choice(['M', 'F']),
        'account_balance_before': balance_before,
        'account_balance_after': balance_after,
        'is_fraud': is_fraud
    })

os.makedirs('data', exist_ok=True)
df = pd.DataFrame(data)
df.to_csv('data/banking_transactions.csv', index=False)

fraud_count = df['is_fraud'].sum()
print(f"[OK] Dataset saved to data/banking_transactions.csv")
print(f"     Total : {len(df):,} transactions")
print(f"     Fraud : {fraud_count:,} ({fraud_count/len(df)*100:.1f}%)")
print(f"     Legit : {len(df)-fraud_count:,}")
