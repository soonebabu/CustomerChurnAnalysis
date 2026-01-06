
# Features to use for churn prediction
# Based on telecom industry experience
FEATURES_TO_USE = [
    # Basic customer info
    'innet_months',      # How long with company
    'total_revenue',     # Total money spent
    'life_time_value',   # Customer lifetime value
    
    # Usage patterns
    'mou',               # Minutes of phone calls
    'dou',               # Data usage in MB/GB
    'total_topup',       # Total top-up amount
    
    # Recent activity
    'one_month_revenue', # Revenue last month
    'three_month_revenue', # Revenue last 3 months
    
    # Customer details
    'age',               # Customer age
    'pay_type',          # Prepaid or postpaid
    'user_state',        # Active, inactive, etc.
    
    # Additional useful features
    'roam_usage',        # Whether customer roams
    'service_usage',     # Voice, data, or both
    'arpu_cate',         # Revenue category
    'education',         # Education level
    'province',          # Location
]

# Model settings
TEST_SIZE = 0.2          # 20% for testing, 80% for training
RANDOM_STATE = 42        # For reproducible results

# Churn definition
CHURN_THRESHOLD = 0.5    # Probability threshold for churn classification

# File paths
DATA_FILE = "customer_data.csv"
MODEL_SAVE_DIR = "saved_models/"