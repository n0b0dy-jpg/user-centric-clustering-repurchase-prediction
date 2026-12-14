# Data Dictionary

## Target and identifier
| Column | Meaning | Model input? |
|---|---|---|
| `CustomerID` | Customer identifier | No |
| `Repurchase_Label` | Binary target: repurchase during the prediction window | Target only |

## RFM features
| Column | Meaning |
|---|---|
| `Recency` | Days since the customer's most recent purchase in the observation window |
| `Frequency` | Number of customer orders/invoices in the observation window |
| `Monetary` | Sum of positive line-item sales value in the observation window |

## Behavioral features
| Column | Meaning |
|---|---|
| `AvgOrderValue` | Average order value |
| `MonetaryStd` | Standard deviation of order-level monetary value |
| `MaxOrderValue` | Maximum order value |
| `MedianOrderValue` | Median order value |
| `TotalQuantity` | Total purchased quantity |
| `AvgQuantity` | Average quantity per order |
| `QtyStd` | Standard deviation of order quantity |
| `ProductsPerOrder` | Average distinct products per order |
| `AvgUnitPrice` | Average unit price |
| `UnitPriceStd` | Standard deviation of unit price |
| `MaxUnitPrice` | Maximum unit price |
| `UniqueProducts` | Number of distinct products purchased |
| `ActiveDays` | Number of distinct purchase dates |
| `TenureDays` | Days between first and last observed purchase |
| `IsUK` | Whether the customer is located in the United Kingdom |
| `AvgDaysBetweenOrders` | Average interval between distinct active purchase dates as implemented in the supplied feature pipeline |
| `RecentOrders` | Number of recent orders in the observation window |
| `RecentMonetary` | Monetary value from recent orders |
| `ActiveDayRatio` | Ratio of active purchase days to the observation-window duration |
| `HighValueOrders` | Count of high-value orders, using the threshold defined in the data-preparation code |

## Generated clustering features
| Column | Meaning |
|---|---|
| `Cluster_ID` | K-Means cluster assignment from the training-fitted RFM model |
| `Cluster_Distance_0` | Distance to cluster-0 centroid in transformed/scaled RFM space |
| `Cluster_Distance_1` | Distance to cluster-1 centroid in transformed/scaled RFM space |
| `Cluster_Distance_Min` | Minimum distance to any centroid |

**Important:** Monetary is based on the supplied positive-quantity/positive-sales cleaning pipeline. It should not be described as net revenue after returns unless returns have explicitly been accounted for.
