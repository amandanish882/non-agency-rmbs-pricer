# PROJECT_SPECS: RMBS OAS Platform

Loan-level prepay + credit + severity models feeding a Hull-White OAS pricer on a non-agency RMBS waterfall.

## Desk context

- **Asset class:** Credit / Securitized
- **Desk:** SPG QTR — Non-Agency RMBS
- **Primary instruments:** Non-agency RMBS (prime/Alt-A senior and mezz tranches), Agency loan-level (Freddie SF + Fannie SF, training only)
- **Data sources:** Freddie Mac SF Loan-Level, Fannie Mae SF Loan Performance, SEC EDGAR ABS-EE XML (one canonical non-agency deal), FRED (DGS1MO-DGS30, MORTGAGE30US, HPI), FHFA HPI
- **Benchmark curve tickers:** DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2, DGS5, DGS10, DGS30, MORTGAGE30US

## Event-driven layer

- **Event:** 
- **Event source:** 
- **Frequency:** 

## Enabled modules

- `include_data_ingest`
- `include_curves`
- `include_signal`
- `include_cpp_kernel`

## Disabled modules

- ~~`include_sentiment`~~
- ~~`include_trading`~~
- ~~`include_execution`~~

## Raw config

```python
{
  "project_name": "RMBS OAS Platform",
  "project_slug": "rmbs_oas_platform",
  "asset_class": "Credit / Securitized",
  "desk": "SPG QTR \u2014 Non-Agency RMBS",
  "tagline": "Loan-level prepay + credit + severity models feeding a Hull-White OAS pricer on a non-agency RMBS waterfall.",
  "primary_instruments": [
    "Non-agency RMBS (prime/Alt-A senior and mezz tranches)",
    "Agency loan-level (Freddie SF + Fannie SF, training only)"
  ],
  "data_sources": [
    "Freddie Mac SF Loan-Level",
    "Fannie Mae SF Loan Performance",
    "SEC EDGAR ABS-EE XML (one canonical non-agency deal)",
    "FRED (DGS1MO-DGS30, MORTGAGE30US, HPI)",
    "FHFA HPI"
  ],
  "benchmark_curve_tickers": [
    "DGS1MO",
    "DGS3MO",
    "DGS6MO",
    "DGS1",
    "DGS2",
    "DGS5",
    "DGS10",
    "DGS30",
    "MORTGAGE30US"
  ],
  "event_name": "",
  "event_data_source_url": "",
  "event_frequency": "",
  "include_data_ingest": true,
  "include_sentiment": false,
  "include_curves": true,
  "include_trading": false,
  "include_signal": true,
  "include_execution": false,
  "include_cpp_kernel": true,
  "include_notebook": true,
  "target_dir": "/Users/amand/Library/CloudStorage/OneDrive-Personal/Quant 300/Projects 12 Feb/RMBSstructure/rmbs_oas_platform"
}
```
