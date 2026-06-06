import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

def generate_sample_data(n_customers=1000):
    """
    Generate sample customer data including thin-file customers
    """
    
    # Customer types
    customer_types = ['thick_file', 'thin_file', 'no_history']
    type_weights = [0.6, 0.3, 0.1]  # 60% traditional, 30% thin, 10% no history
    
    data = []
    
    for i in range(n_customers):
        customer_type = np.random.choice(customer_types, p=type_weights)
        
        # Basic demographics
        age = np.random.randint(18, 70)
        
        # Income (with some relationship to age)
        if age < 25:
            income = np.random.normal(30000, 10000)
        elif age < 40:
            income = np.random.normal(50000, 20000)
        elif age < 55:
            income = np.random.normal(70000, 30000)
        else:
            income = np.random.normal(60000, 25000)
        
        income = max(10000, abs(income))
        
        # Credit history based on customer type
        if customer_type == 'thick_file':
            credit_history_length = np.random.randint(24, 360)  # 2-30 years
            num_credit_accounts = np.random.randint(3, 15)
            credit_score = np.random.normal(700, 50)
            existing_debt = income * np.random.uniform(0.1, 0.5)
            
        elif customer_type == 'thin_file':
            credit_history_length = np.random.randint(0, 24)  # 0-2 years
            num_credit_accounts = np.random.randint(0, 3)
            credit_score = np.nan  # No credit score
            existing_debt = income * np.random.uniform(0, 0.3)
            
        else:  # no_history
            credit_history_length = 0
            num_credit_accounts = 0
            credit_score = np.nan
            existing_debt = 0
        
        # Loan amount (typically related to income)
        loan_amount = income * np.random.uniform(0.2, 0.8)
        
        # Alternative data for thin-file customers
        if customer_type in ['thin_file', 'no_history']:
            # Utility payment history (0-1, 1 is good)
            utility_payment_history = np.random.beta(2, 1) if np.random.random() > 0.2 else np.random.beta(1, 2)
            
            # Employment stability (years)
            employment_years = np.random.randint(0, min(10, age - 18))
            
            # Banking behavior (transaction volume)
            transaction_volume = np.random.exponential(50) * 1000
            
            # Digital footprint (0-1)
            online_activity_score = np.random.random()
        else:
            utility_payment_history = np.random.beta(5, 1)  # Generally good
            employment_years = np.random.randint(1, 20)
            transaction_volume = np.random.exponential(100) * 1000
            online_activity_score = np.random.beta(3, 1)
        
        # Fraud indicators (some customers are fraudulent)
        is_fraud = np.random.random() < 0.05  # 5% fraud rate
        
        if is_fraud:
            
                        # Fraudulent patterns
            existing_debt = income * np.random.uniform(0.8, 1.5)  # High debt
            loan_amount = income * np.random.uniform(1.0, 2.0)    # Requesting too much
            transaction_volume = transaction_volume * 10           # Unusual transaction patterns
            utility_payment_history = np.random.beta(1, 5)        # Poor payment history
        else:
            # Normal patterns
            existing_debt = existing_debt if 'existing_debt' in locals() else income * np.random.uniform(0.1, 0.4)
            loan_amount = loan_amount if 'loan_amount' in locals() else income * np.random.uniform(0.2, 0.5)
        
        customer = {
            'customer_id': f'CUST_{i+1:05d}',
            'age': age,
            'income': round(income, 2),
            'credit_history_length': credit_history_length,
            'num_credit_accounts': num_credit_accounts,
            'credit_score': credit_score,
            'loan_amount': round(loan_amount, 2),
            'existing_debt': round(existing_debt, 2),
            'utility_payment_history': round(utility_payment_history, 3),
            'employment_years': employment_years,
            'transaction_volume': round(transaction_volume, 2),
            'online_activity_score': round(online_activity_score, 3),
            'customer_type': customer_type,
            'is_fraud': is_fraud
        }
        
        data.append(customer)
    
    df = pd.DataFrame(data)
    
    # Add derived features
    df['debt_to_income'] = df['existing_debt'] / (df['income'] + 1)
    df['loan_to_income'] = df['loan_amount'] / (df['income'] + 1)
    df['payment_capacity'] = 1 - df['debt_to_income']
    
    # Add location data (simulated)
    locations = ['Urban', 'Suburban', 'Rural']
    df['location'] = np.random.choice(locations, size=len(df), p=[0.5, 0.3, 0.2])
    
    # Add geographic risk based on location
    location_risk = {'Urban': 0.4, 'Suburban': 0.3, 'Rural': 0.2}
    df['location_risk_score'] = df['location'].map(location_risk)
    
    # Add some missing values (realistic data)
    missing_mask = np.random.random(size=len(df)) < 0.05
    df.loc[missing_mask, 'credit_history_length'] = np.nan
    
    return df

if __name__ == "__main__":
    # Generate sample data
    df = generate_sample_data(2000)
    
    # Save to CSV
    df.to_csv('sample_credit_data.csv', index=False)
    print(f"Generated {len(df)} sample records")
    print(f"Customer types: {df['customer_type'].value_counts().to_dict()}")
    print(f"Fraud cases: {df['is_fraud'].sum()}")
    print(f"Thin file customers: {len(df[df['customer_type'].isin(['thin_file', 'no_history'])])}")
    
    # Create a smaller sample for quick testing
    df_sample = df.head(100)
    df_sample.to_csv('sample_credit_data_small.csv', index=False)
    print("\nAlso created small sample with 100 records")