import unittest
from importlib.resources import as_file, files

from swapi_model.pickup_ion.inflow_vector import InflowVector


class TestInflowVector(unittest.TestCase):
    def test_from_bundled_file(self):
        vector = InflowVector.from_bundled_file()
        self.assertIsInstance(vector, InflowVector)
        self.assertEqual(25.4, vector.speed_km_per_s)
        self.assertEqual(255.7, vector.longitude_deg_eclipj2000)
        self.assertEqual(5.1, vector.latitude_deg_eclipj2000)

    def test_raises_parse_error(self):
        with (
            as_file(files("swapi_model") / "data") as data,
            self.assertRaises(AssertionError) as exc_ctx,
        ):
            InflowVector.from_file(
                data / "imap_swapi_density-of-neutral-helium-lut_20241023_v002.dat"
            )

        self.assertEqual(
            "Failed to parse Inflow Vector from imap_swapi_density-of-neutral-helium-lut_20241023_v002.dat",
            str(exc_ctx.exception),
        )


if __name__ == "__main__":
    unittest.main()
