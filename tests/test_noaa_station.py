"""Synthetic unit fixtures ONLY, not NOAA observations or demo content."""
import unittest
from experiments.noaa_station import parse_station, number, validate_url

FIXTURE='''Name:
Synthetic parser test
Polygon Middle Longitude:
69.5750
Polygon Middle Latitude:
22.2250
YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max
2026 01 02 20 30 25 0.1 0.0 0.0 0
2026 01 01 20 30 25 -0.2 0.0 -999 0
'''
class StationTests(unittest.TestCase):
    def test_parse_sort_null(self):
        parsed=parse_station(FIXTURE)
        self.assertEqual(parsed['marker']['lat'],22.225)
        self.assertEqual(parsed['rows'][0]['date'],'2026-01-01')
        self.assertIsNone(parsed['rows'][0]['dhw_c_weeks'])
        self.assertEqual(parsed['rows'][1]['alert_code'],0)
    def test_header_drift(self):
        with self.assertRaises(ValueError): parse_station(FIXTURE.replace('SST_MIN','UNKNOWN'))
    def test_duplicate(self):
        with self.assertRaises(ValueError): parse_station(FIXTURE+FIXTURE.splitlines()[-1]+'\n')
    def test_invalid_date(self):
        with self.assertRaises(ValueError): parse_station(FIXTURE.replace('2026 01 02','2026 02 30'))
    def test_missing_metadata(self):
        with self.assertRaises(ValueError): parse_station(FIXTURE.replace('Polygon Middle Latitude:','Missing:'))
    def test_missing_values(self):
        for value in ['NaN','-999','9999','inf']:
            self.assertIsNone(number(value,'sst_c'))
        self.assertIsNone(number('1.5','alert_code'))
        self.assertIsNone(number('-1','dhw_c_weeks'))
    def test_url_allowlist(self):
        validate_url('https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt')
        for url in ('http://www.coralreefwatch.noaa.gov','https://example.com','https://coralreefwatch.noaa.gov:9999','https://coralreefwatch.noaa.gov@example.com'):
            with self.assertRaises(ValueError): validate_url(url)

if __name__=='__main__': unittest.main()
