from tillvisionio.vws import VWSDataManager
import pathlib as pl


def test_fura_metadata_load():
    """
    Testing the function tillvisionio.vws.VWSDataManager.get_metadata_two_wavelengths

    """

    test_vws_log = pl.Path(__file__).parent / "testFiles" / "fura" / "131119_locust_ip44.vws.log"

    vws_manager = VWSDataManager(test_vws_log)

    wl1_df, wl2_df = vws_manager.get_metadata_two_wavelengths(wavelengths=(340, 380))

    wl1_labels = ["Fluo340nm_beam", "Fluo340nm_00"]
    wl2_labels = ["Fluo380nm_beam", "Fluo380nm_00"]

    wl1_label_diff = set(wl1_df["Label"]).symmetric_difference(set(wl1_labels))
    assert wl1_label_diff == set()

    wl2_label_diff = set(wl2_df["Label"]).symmetric_difference(set(wl2_labels))
    assert wl2_label_diff == set()


if __name__ == "__main__":

    test_fura_metadata_load()

