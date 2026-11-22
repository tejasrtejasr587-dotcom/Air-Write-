"""Profile persistence and isolation, using only temporary user directories."""
from dataclasses import replace
import json

import pytest

import core.profile_storage as storage
from core.personalization import PersonalProfile
from core.profile_storage import ProfileLibrary, ProfileStorage


@pytest.fixture
def tmp_path(tmp_path_factory):
    # Profile IDs add a directory level. Keep pytest's already long Windows
    # sandbox temporary root below MAX_PATH without changing production paths.
    return tmp_path_factory.mktemp("p")


def test_library_is_read_only_until_a_user_creates_profile(tmp_path, monkeypatch):
    root = tmp_path / "profiles" / "airwrite"
    monkeypatch.setattr(storage, "PROFILE_ROOT", root)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    library = ProfileLibrary()
    assert library.root == root
    assert library.active is None and library.list_profiles() == []
    assert not root.exists()


def test_names_are_display_text_and_selection_survives_restart(tmp_path):
    library = ProfileLibrary(tmp_path / "users")
    first = library.create("  Tejas / right hand  ")
    second = library.create("Second hand")
    assert first["name"] == "Tejas / right hand"
    assert len(first["id"]) == 32 and first["id"] != second["id"]
    assert library.folder(first["id"]).parent == library.root
    assert library.folder(first["id"]).name == first["id"]
    assert library.active == second
    reopened = ProfileLibrary(library.root)
    assert reopened.active == second
    reopened.select(first["id"])
    assert library.active == first
    assert {entry["id"] for entry in library.list_profiles()} == {first["id"], second["id"]}
    selected = library.active
    selected["name"] = "changed only in memory"
    assert library.active == first


def test_new_users_and_missing_profiles_never_inherit_guest_data(tmp_path, monkeypatch):
    legacy = tmp_path / "my_setup.json"
    legacy.write_text(json.dumps({"beta": 0.09, "reach_box": [0.3, 0.3, 0.6, 0.6]}))
    monkeypatch.setattr(ProfileStorage, "LEGACY_SETUP", legacy)
    library = ProfileLibrary(tmp_path / "users")
    created = library.create("Blank user")
    path = library.folder(created["id"]) / storage.PROFILE_FILENAME
    profile = ProfileStorage(path).load()
    assert profile.name == "Blank user"
    assert profile.beta == PersonalProfile().beta
    assert profile.reach_box == PersonalProfile().reach_box
    path.unlink()
    assert ProfileStorage(path).load().beta == PersonalProfile().beta
    assert json.loads(legacy.read_text())["beta"] == 0.09


def test_settings_calibration_and_recordings_stay_in_selected_folder(tmp_path):
    library = ProfileLibrary(tmp_path / "users")
    a, b = library.create("A"), library.create("B")
    a_dir, b_dir = library.folder(a["id"]), library.folder(b["id"])
    first = ProfileStorage(a_dir / storage.PROFILE_FILENAME)
    second = ProfileStorage(b_dir / storage.PROFILE_FILENAME)
    first.save(replace(first.load(), beta=0.07))
    second.save(replace(second.load(), beta=0.01))
    a_record = first.export_recording("trial-1", [{"x": 10}])
    b_record = second.export_recording("trial-1", [{"x": 20}])
    (a_dir / "my_setup.json").write_text('{"reach_box":[0.2,0.2,0.8,0.8]}')
    assert a_record == a_dir / "recordings" / "trial-1.json"
    assert b_record == b_dir / "recordings" / "trial-1.json"
    assert first.load().beta == 0.07 and second.load().beta == 0.01
    assert not (b_dir / "my_setup.json").exists()
    assert first.delete_recording("trial-1")
    assert not first.delete_recording("trial-1")
    assert json.loads(b_record.read_text())["samples"] == [{"x": 20}]


def test_legacy_guest_migration_remains_available(tmp_path, monkeypatch):
    guest = tmp_path / "airwrite-personal-profile.json"
    legacy = tmp_path / "my_setup.json"
    legacy.write_text(json.dumps({"beta": 0.06, "reach_box": [0.2, 0.2, 0.8, 0.8]}))
    monkeypatch.setattr(ProfileStorage, "DEFAULT_PATH", guest)
    monkeypatch.setattr(ProfileStorage, "LEGACY_SETUP", legacy)
    monkeypatch.setattr(ProfileStorage, "LEGACY_CONFIG", tmp_path / "absent.json")
    profile = ProfileStorage().load()
    assert profile.beta == 0.06 and profile.reach_box == (0.2, 0.2, 0.8, 0.8)
    assert not guest.exists() and legacy.exists()


def test_corrupt_named_profile_does_not_fall_back_to_guest(tmp_path, monkeypatch):
    legacy = tmp_path / "my_setup.json"
    legacy.write_text('{"beta":0.08}')
    monkeypatch.setattr(ProfileStorage, "LEGACY_SETUP", legacy)
    path = tmp_path / "user" / storage.PROFILE_FILENAME
    path.parent.mkdir()
    path.write_text('{"broken"')
    with pytest.raises(ValueError, match="Profile load failed"):
        ProfileStorage(path).load()
    assert path.read_text() == '{"broken"'


@pytest.mark.parametrize("name", ["", "  ", "x" * 81, "line\nbreak", None])
def test_invalid_names_do_not_create_files(tmp_path, name):
    library = ProfileLibrary(tmp_path / "users")
    with pytest.raises(ValueError):
        library.create(name)
    assert not library.root.exists()


def test_duplicate_names_do_not_change_selection(tmp_path):
    library = ProfileLibrary(tmp_path)
    original = library.create("Tejas")
    with pytest.raises(ValueError, match="already exists"):
        library.create("teJAS")
    assert library.active == original and len(library.list_profiles()) == 1


@pytest.mark.parametrize("profile_id", ["../guest", "C:\\outside", "a" * 32, None])
def test_only_registered_opaque_ids_can_be_selected(tmp_path, profile_id):
    library = ProfileLibrary(tmp_path)
    original = library.create("Original")
    with pytest.raises(ValueError):
        library.select(profile_id)
    with pytest.raises(ValueError):
        library.folder(profile_id)
    assert library.active == original


def test_bad_selection_metadata_is_not_silently_overwritten(tmp_path):
    library = ProfileLibrary(tmp_path)
    library.create("Saved")
    library.selection_path.write_text('{"schema_version":99}')
    with pytest.raises(ValueError, match="selected profile"):
        ProfileLibrary(tmp_path).active
    assert library.selection_path.read_text() == '{"schema_version":99}'


def test_recording_ids_cannot_escape_selected_directory(tmp_path):
    profile_store = ProfileStorage(tmp_path / storage.PROFILE_FILENAME)
    for trial_id in ("../other", "C:\\other", "folder/file", ""):
        with pytest.raises(ValueError):
            profile_store.export_recording(trial_id, [])
        with pytest.raises(ValueError):
            profile_store.delete_recording(trial_id)
    assert not list(tmp_path.iterdir())
