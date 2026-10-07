ERRALS data are not distributed with the package.
To run the replication, place here:
  MODENA_ERRALS_master_v1.xlsx   (sheet PATIENTS)
  population_single_year.csv     (columns sex, age, year, population: resident population of
                                  Emilia-Romagna on 1 January by sex and single year of age, ISTAT)
then set enabled: true for ERRALS in config.yaml, or run:
  python -m alscurve --config config.yaml --cohort PARALS --cohort ERRALS
