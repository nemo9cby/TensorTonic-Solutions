# Column Selection

A table of bike rentals might contain the station, trip duration and rider type for every trip. To study how long trips last, you need just the durations. Keeping their original order lets you relate each one back to its trip.

## One label identifies a column

A **column label** tells you which field to read, even when that field moves. In a table with fields Bike, Minutes and Station, the Minutes column stays meaningful if somebody puts Station first.

Suppose three bikes make trips lasting 12, 7 and 12 minutes. Reading down Minutes gives 12, 7, 12. Both occurrences of 12 matter because they describe different trips. There are three observations and two distinct durations.

## A Series still has row labels

Selecting one unique column by its label gives a **Series**, a one-dimensional sequence with a label for each row. Requesting a collection of columns keeps the two-dimensional table structure, even when the collection has a single name.

A direct label lookup expects the name to exist. A missing name raises a KeyError. An optional lookup can instead give a fallback, which is useful when a field is genuinely optional.

If the trip labels are 41, 58 and 63, the second observation has label 58 and value 7. A plain list of durations keeps the sequence of measurements and leaves the trip labels behind.

## Common mistakes to avoid

- **Using a fixed position** selects the wrong field when the columns move.
- **Counting unique durations** merges trips that happened to take the same time.
- **Including row labels** adds identifiers to a list intended for measurements.