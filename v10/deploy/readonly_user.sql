-- Run once as a MySQL admin. The training pipeline only reads.
CREATE USER IF NOT EXISTS 'wattup_ml'@'%' IDENTIFIED BY 'CHANGE_ME';
GRANT SELECT ON wattup.charging_stations TO 'wattup_ml'@'%';
GRANT SELECT ON wattup.chargers TO 'wattup_ml'@'%';
GRANT SELECT ON wattup.charger_status_observations TO 'wattup_ml'@'%';
GRANT SELECT ON wattup.collection_runs TO 'wattup_ml'@'%';
GRANT SELECT ON wattup.collection_run_pages TO 'wattup_ml'@'%';
GRANT SELECT ON wattup.eta_prediction_samples TO 'wattup_ml'@'%';
