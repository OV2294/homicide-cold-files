# Cold Case Dashboard: Power BI Desktop

## Setup
1. Get data > Text/CSV > `data/cold_cases.csv` > Load. Table name: `cold_cases`.
2. View > Themes > Browse for themes > `powerbi/theme.json`.
3. Table view: select `Month` > Sort by column > `MonthNo`.
4. Set Data category: City = City, State = State or Province, Latitude, Longitude.
5. Set `Year` to Don't summarize.

## Measures (New measure, one at a time)
    Total Cases = COUNTROWS(cold_cases)
    Cold Cases = SUM(cold_cases[Cold])
    Solved Cases = [Total Cases] - [Cold Cases]
    Cold Rate = DIVIDE([Cold Cases], [Total Cases])
Format `Cold Rate` as a percentage with 1 decimal.

## Page 1: Overview
- 4 cards: Total Cases, Solved Cases, Cold Cases, Cold Rate
- Line chart: X = Year, Y = Cold Rate
- Donut: Legend = Disposition, Values = Total Cases
- Slicers: Year, City

## Page 2: Geography
- Map: Latitude, Longitude, Bubble size = Cold Cases
- Bar chart: Y = City, X = Cold Rate (filter: Top 10 by Cold Rate)
- Table: City, Total Cases, Cold Cases, Cold Rate

## Page 3: Victim patterns
- Column chart: AgeGroup by Cold Rate
- Bar chart: VictimRace by Cold Rate
- Column chart: VictimSex by Cold Rate
- Matrix: Rows = AgeGroup, Columns = VictimSex, Values = Cold Rate
- Line chart: Month by Cold Rate

## Page 4: Model insights
- Insert > Image > `outputs/shap.png`
- Text box: Gradient Boosting, 62.6% accuracy, ROC AUC 0.677
- Text box: association is not cause; not for real investigations

## If the map is blank
File > Options > Security > enable map and filled map visuals.
