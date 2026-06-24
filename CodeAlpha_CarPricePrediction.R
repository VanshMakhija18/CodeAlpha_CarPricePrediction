#   CAR PRICE PREDICTION — CodeAlpha Internship Task 3

library(ggplot2)
library(caret)
library(rpart)
library(randomForest)

# Loading dataset
setwd("C:\\Users\\makhi\\Downloads")
df <- read.csv("car data.csv", stringsAsFactors = FALSE)

# Exploratory Data Analysis

cat(sprintf("   Rows: %d  |  Columns: %d\n", nrow(df), ncol(df)))

cat("\n First 6 rows:\n")
print(head(df))

cat("\n Summary:\n")
print(summary(df))

cat("\n Missing values:", sum(is.na(df)), "\n")

# Feature Engineering
# Car Age is more meaningful than Year alone
df$Car_Age <- 2025 - df$Year

# Price Depreciation = how much value has been lost
df$Depreciation <- df$Present_Price - df$Selling_Price

# Encode categorical columns as numbers (required for ML models)
df$Fuel_Type    <- as.numeric(factor(df$Fuel_Type))    # Petrol=2, Diesel=1, CNG=3
df$Selling_type  <- as.numeric(factor(df$Selling_type))  # Dealer=1, Individual=2
df$Transmission <- as.numeric(factor(df$Transmission)) # Automatic=1, Manual=2


# VISUALISATION for EDA — Present Price vs Selling Price 
p3 <- ggplot(df, aes(x = Present_Price, y = Selling_Price)) +
  geom_point(alpha = 0.5, color = "green", size = 2.5) +
  geom_smooth(method = "lm", color = "red",
              se = TRUE, linewidth = 1) +
  geom_abline(slope = 1, intercept = 0,
              linetype = "dashed", color = "grey") +
  scale_x_continuous(labels = function(x) paste0("₹", x, "L")) +
  scale_y_continuous(labels = function(x) paste0("₹", x, "L")) +
  labs(title    = "Present (Showroom) Price vs Selling Price",
       subtitle = "Points below dashed line = cars sold below showroom price (expected)",
       x = "Present Price (Lakhs)", y = "Selling Price (Lakhs)") +
  theme_minimal(base_size = 12) +
  theme(plot.title    = element_text(face = "bold", size = 13),
        plot.subtitle = element_text(color = "grey"))

print(p3)

# PREPROCESSING 
# Drop columns not used as features
df_model <- df[, c("Selling_Price", "Present_Price", "Driven_kms",
                    "Fuel_Type", "Selling_type", "Transmission",
                    "Owner", "Car_Age")]

set.seed(42) #for reproducibility
train_idx <- createDataPartition(df_model$Selling_Price, p = 0.8, list = FALSE)
train_df  <- df_model[ train_idx, ]
test_df   <- df_model[-train_idx, ]

cat(sprintf("\n️  Train size: %d  |  Test size: %d\n",
            nrow(train_df), nrow(test_df)))


# MODEL 1 — LINEAR REGRESSION
lr_model  <- lm(Selling_Price ~ ., data = train_df)
lr_pred   <- predict(lr_model, test_df)
lr_rmse   <- sqrt(mean((test_df$Selling_Price - lr_pred)^2))
lr_r2     <- cor(test_df$Selling_Price, lr_pred)^2

cat(sprintf("\n Linear Regression\n"))
cat(sprintf(" R² Score : %.4f  (%.1f%% variance explained)\n", lr_r2, lr_r2*100))
cat(sprintf(" RMSE     : ₹%.2f Lakhs\n", lr_rmse))


# MODEL 2 — DECISION TREE 
dt_model <- rpart(Selling_Price ~ ., data = train_df, method = "anova")
dt_pred  <- predict(dt_model, test_df)
dt_rmse  <- sqrt(mean((test_df$Selling_Price - dt_pred)^2))
dt_r2    <- cor(test_df$Selling_Price, dt_pred)^2

cat(sprintf("\n Decision Tree\n"))
cat(sprintf("   R² Score : %.4f  (%.1f%% variance explained)\n", dt_r2, dt_r2*100))
cat(sprintf("   RMSE     : ₹%.2f Lakhs\n", dt_rmse))


# MODEL 3 — RANDOM FOREST 
rf_model <- randomForest(Selling_Price ~ ., data = train_df,
                          ntree = 100, random.seed = 42)
rf_pred  <- predict(rf_model, test_df)
rf_rmse  <- sqrt(mean((test_df$Selling_Price - rf_pred)^2))
rf_r2    <- cor(test_df$Selling_Price, rf_pred)^2

cat(sprintf("\n Random Forest (100 trees)\n"))
cat(sprintf("   R² Score : %.4f  (%.1f%% variance explained)\n", rf_r2, rf_r2*100))
cat(sprintf("   RMSE     : ₹%.2f Lakhs\n", rf_rmse))


#  VISUALISATION 5 — Actual vs Predicted (Best Model) 
results_df <- data.frame(
  Actual    = test_df$Selling_Price,
  Predicted = rf_pred
)

p5 <- ggplot(results_df, aes(x = Actual, y = Predicted)) +
  geom_point(color = "blue", alpha = 0.7, size = 3) +
  geom_abline(slope = 1, intercept = 0,
              color = "red", linewidth = 1, linetype = "dashed") +
  scale_x_continuous(labels = function(x) paste0("₹", x, "L")) +
  scale_y_continuous(labels = function(x) paste0("₹", x, "L")) +
  labs(title    = "Actual vs Predicted Selling Price (Random Forest)",
       subtitle = "Points on the dashed line = perfect prediction",
       x = "Actual Price (Lakhs)", y = "Predicted Price (Lakhs)") +
  theme_minimal(base_size = 12) +
  theme(plot.title    = element_text(face = "bold", size = 13),
        plot.subtitle = element_text(color = "grey"))

print(p5)



# VISUALISATION 6 - Feature Importance (Random Forest) -
importance_df <- data.frame(
  Feature   = rownames(importance(rf_model)),
  Importance = importance(rf_model)[, 1]
)
importance_df <- importance_df[order(-importance_df$Importance), ]

p6 <- ggplot(importance_df, aes(x = reorder(Feature, Importance),
                                  y = Importance, fill = Importance)) +
  geom_col(show.legend = FALSE, width = 0.6) +
  geom_text(aes(label = round(Importance, 0)),
            hjust = -0.15, size = 3.8, fontface = "bold") +
  scale_fill_gradient(low = "orange", high = "red") +
  scale_y_continuous(limits = c(0, max(importance_df$Importance) * 1.15)) +
  coord_flip() +
  labs(title    = "Feature Importance — Random Forest",
       subtitle = "Which features affect car price the most?",
       x = NULL, y = "Importance Score") +
  theme_minimal(base_size = 12) +
  theme(plot.title    = element_text(face = "bold", size = 13),
        plot.subtitle = element_text(color = "grey"))

print(p6)
cat(" Plot 6 done — Feature Importance\n")


# MODEL COMPARISON CHART 
comparison_df <- data.frame(
  Model = c("Linear Regression", "Decision Tree", "Random Forest"),
  R2    = c(lr_r2, dt_r2, rf_r2) * 100,
  RMSE  = c(lr_rmse, dt_rmse, rf_rmse)
)

# SAMPLE PREDICTION 
sample_car <- data.frame(
  Present_Price = 9.85,   # showroom price
  Driven_kms    = 25000,  # kms driven
  Fuel_Type     = 2,      # Petrol
  Selling_type   = 1,      # Dealer
  Transmission  = 2,      # Manual
  Owner         = 0,      # first owner
  Car_Age       = 5       # 5 years old
)

predicted_price <- predict(rf_model, sample_car)


# KEY INSIGHTS 
best_model <- comparison_df$Model[which.max(comparison_df$R2)]
best_r2    <- max(comparison_df$R2)
best_rmse  <- comparison_df$RMSE[which.max(comparison_df$R2)]

cat("    KEY INSIGHTS\n")
cat(sprintf("   Best Model     : %s\n", best_model))
cat(sprintf("   R² Score       : %.2f%%\n", best_r2))
cat(sprintf("   RMSE           : ₹%.2f Lakhs avg error\n", best_rmse))
cat(sprintf("   Avg Sell Price : ₹%.2f Lakhs\n", mean(df$Selling_Price)))
cat(sprintf("   Top Feature    : %s\n", importance_df$Feature[1]))
cat(sprintf("   Sample Predict : ₹%.2f Lakhs\n", predicted_price))
cat("       (5yr old petrol car, 25k kms, showroom ₹9.85L)\n")
