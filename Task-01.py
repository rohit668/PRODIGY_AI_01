import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load the dataset
# Note: You'll need to download the data from the Kaggle link first
# Let me create a sample approach with simulated data if actual data isn't available
print("House Price Prediction using Linear Regression")
print("=" * 50)

# Since we can't directly download from Kaggle, I'll show two approaches:
# 1. Using simulated data that mimics the structure
# 2. Instructions for using actual data

# APPROACH 1: Create synthetic data for demonstration
def create_synthetic_data(n_samples=1000):
    """Create synthetic house price data for demonstration"""
    np.random.seed(42)
    
    # Generate square footage (1200 to 4000 sqft)
    square_footage = np.random.randint(1200, 4001, n_samples)
    
    # Generate bedrooms (1 to 6)
    bedrooms = np.random.randint(1, 7, n_samples)
    
    # Generate bathrooms (1 to 4)
    bathrooms = np.random.randint(1, 5, n_samples)
    
    # Generate price based on features with some noise
    # Base price formula: $100 per sqft + $20,000 per bedroom + $15,000 per bathroom
    base_price = (
        square_footage * 100 + 
        bedrooms * 20000 + 
        bathrooms * 15000
    )
    
    # Add some noise and non-linearity
    noise = np.random.normal(0, 25000, n_samples)
    price = base_price + noise
    
    # Ensure no negative prices
    price = np.maximum(price, 100000)
    
    # Create DataFrame
    data = pd.DataFrame({
        'SquareFootage': square_footage,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Price': price
    })
    
    return data

# Create synthetic data
print("\n1. Creating/Loading Dataset...")
data = create_synthetic_data(1000)
print(f"Dataset created with {len(data)} samples")
print("\nFirst 5 rows of the dataset:")
print(data.head())

# Display basic statistics
print("\nDataset Statistics:")
print(data.describe())

# EDA: Visualize the data
print("\n2. Exploratory Data Analysis...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Distribution of target variable
axes[0, 0].hist(data['Price'], bins=30, edgecolor='black')
axes[0, 0].set_title('Distribution of House Prices')
axes[0, 0].set_xlabel('Price ($)')
axes[0, 0].set_ylabel('Frequency')

# Square footage vs Price
axes[0, 1].scatter(data['SquareFootage'], data['Price'], alpha=0.6)
axes[0, 1].set_title('Square Footage vs Price')
axes[0, 1].set_xlabel('Square Footage (sqft)')
axes[0, 1].set_ylabel('Price ($)')

# Bedrooms vs Price
bedroom_avg = data.groupby('Bedrooms')['Price'].mean()
axes[0, 2].bar(bedroom_avg.index, bedroom_avg.values)
axes[0, 2].set_title('Average Price by Number of Bedrooms')
axes[0, 2].set_xlabel('Bedrooms')
axes[0, 2].set_ylabel('Average Price ($)')

# Bathrooms vs Price
bathroom_avg = data.groupby('Bathrooms')['Price'].mean()
axes[1, 0].bar(bathroom_avg.index, bathroom_avg.values)
axes[1, 0].set_title('Average Price by Number of Bathrooms')
axes[1, 0].set_xlabel('Bathrooms')
axes[1, 0].set_ylabel('Average Price ($)')

# Correlation heatmap
correlation_matrix = data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', 
            center=0, ax=axes[1, 1])
axes[1, 1].set_title('Feature Correlation Matrix')

# 3D visualization of relationships
from mpl_toolkits.mplot3d import Axes3D
ax = fig.add_subplot(236, projection='3d')
scatter = ax.scatter(data['SquareFootage'], data['Bedrooms'], 
                     data['Price'], c=data['Bathrooms'], 
                     cmap='viridis', alpha=0.6)
ax.set_xlabel('Square Footage')
ax.set_ylabel('Bedrooms')
ax.set_zlabel('Price ($)')
ax.set_title('3D: SqFt, Bedrooms, Price (color=Bathrooms)')
plt.colorbar(scatter, ax=ax, label='Bathrooms')

plt.tight_layout()
plt.savefig('house_price_eda.png', dpi=100, bbox_inches='tight')
plt.show()

# Prepare data for modeling
print("\n3. Preparing Data for Modeling...")

# Features and target
X = data[['SquareFootage', 'Bedrooms', 'Bathrooms']]
y = data['Price']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set size: {len(X_train)} samples")
print(f"Testing set size: {len(X_test)} samples")

# Scale the features (important for comparing coefficients)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the model
print("\n4. Training Linear Regression Model...")
model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("Model trained successfully!")
print(f"Model intercept: ${model.intercept_:,.2f}")

# Display coefficients
feature_names = ['SquareFootage', 'Bedrooms', 'Bathrooms']
print("\nFeature Coefficients (scaled features):")
for name, coef in zip(feature_names, model.coef_):
    print(f"{name}: ${coef:,.2f}")

# Make predictions
print("\n5. Making Predictions...")
y_pred = model.predict(X_test_scaled)

# Calculate and display metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance Metrics:")
print(f"Mean Squared Error (MSE): ${mse:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"R-squared Score: {r2:.4f}")
print(f"Adjusted R-squared: {1 - (1 - r2) * (len(X_test) - 1) / (len(X_test) - X_test.shape[1] - 1):.4f}")

# Visualize predictions vs actual
print("\n6. Visualizing Results...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Predictions vs Actual
axes[0, 0].scatter(y_test, y_pred, alpha=0.6)
axes[0, 0].plot([y_test.min(), y_test.max()], 
                [y_test.min(), y_test.max()], 
                'r--', lw=2)
axes[0, 0].set_xlabel('Actual Prices ($)')
axes[0, 0].set_ylabel('Predicted Prices ($)')
axes[0, 0].set_title('Predictions vs Actual Prices')
axes[0, 0].grid(True)

# Residual plot
residuals = y_test - y_pred
axes[0, 1].scatter(y_pred, residuals, alpha=0.6)
axes[0, 1].axhline(y=0, color='r', linestyle='--')
axes[0, 1].set_xlabel('Predicted Prices ($)')
axes[0, 1].set_ylabel('Residuals ($)')
axes[0, 1].set_title('Residual Plot')
axes[0, 1].grid(True)

# Distribution of residuals
axes[1, 0].hist(residuals, bins=30, edgecolor='black')
axes[1, 0].axvline(x=0, color='r', linestyle='--')
axes[1, 0].set_xlabel('Residuals ($)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('Distribution of Residuals')
axes[1, 0].grid(True)

# Feature importance
importance = np.abs(model.coef_)
features = feature_names
axes[1, 1].bar(features, importance)
axes[1, 1].set_xlabel('Features')
axes[1, 1].set_ylabel('Absolute Coefficient Value')
axes[1, 1].set_title('Feature Importance')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('model_results.png', dpi=100, bbox_inches='tight')
plt.show()

# Test with custom examples
print("\n7. Testing with Custom Examples...")
print("Example predictions for different house configurations:")

# Create test cases
test_cases = pd.DataFrame({
    'SquareFootage': [1500, 2000, 3000, 2500],
    'Bedrooms': [3, 4, 4, 3],
    'Bathrooms': [2, 3, 3, 2]
})

# Scale the test cases
test_cases_scaled = scaler.transform(test_cases)

# Make predictions
predictions = model.predict(test_cases_scaled)

# Display results
for i, (_, row) in enumerate(test_cases.iterrows()):
    print(f"\nHouse {i+1}:")
    print(f"  - {row['SquareFootage']} sqft, {row['Bedrooms']} bedrooms, {row['Bathrooms']} bathrooms")
    print(f"  - Predicted Price: ${predictions[i]:,.2f}")

# Save the model and scaler
import joblib
joblib.dump(model, 'house_price_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\n8. Model saved as 'house_price_model.pkl'")
print("   Scaler saved as 'scaler.pkl'")

# Function to make predictions with new data
def predict_house_price(sqft, bedrooms, bathrooms):
    """Predict house price given features"""
    # Load model and scaler
    model = joblib.load('house_price_model.pkl')
    scaler = joblib.load('scaler.pkl')
    
    # Create input array
    input_data = np.array([[sqft, bedrooms, bathrooms]])
    
    # Scale the input
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    
    return prediction

# Demonstration of the prediction function
print("\n9. Prediction Function Demonstration:")
sample_prediction = predict_house_price(1800, 3, 2)
print(f"Predicted price for 1800 sqft, 3 bedrooms, 2 bathrooms: ${sample_prediction:,.2f}")

print("\n" + "=" * 50)
print("Linear Regression Model Implementation Complete!")
print("=" * 50)