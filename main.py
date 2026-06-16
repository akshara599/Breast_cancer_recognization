import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv(
    'https://raw.githubusercontent.com/gscdit/Breast-Cancer-Detection/refs/heads/master/data.csv'
)

# Remove unnecessary columns
df.drop(columns=['id', 'Unnamed: 32'], inplace=True)

# Encode target column
encoder = LabelEncoder()
df['diagnosis'] = encoder.fit_transform(df['diagnosis'])

# Features and target
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train.values, dtype=torch.float32).view(-1,1)
y_test = torch.tensor(y_test.values, dtype=torch.float32).view(-1,1)

# ANN Model
model = nn.Sequential(
    nn.Linear(X.shape[1], 16),
    nn.ReLU(),

    nn.Linear(16, 8),
    nn.ReLU(),

    nn.Linear(8, 1),
    nn.Sigmoid()
)

# Loss and optimizer
criterion = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

# Training loop
epochs = 100

for epoch in range(epochs):

    # Forward pass
    outputs = model(X_train)

    # Loss
    loss = criterion(outputs, y_train)

    # Clear gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    # Print loss
    if (epoch+1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# Testing
with torch.no_grad():

    predictions = model(X_test)

    predicted = (predictions > 0.5).float()

    accuracy = (predicted == y_test).float().mean()

    print(f"Accuracy: {accuracy.item()*100:.2f}%")