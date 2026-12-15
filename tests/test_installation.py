def test_package_import() -> None:
    import hdb_analysis

    assert hdb_analysis.__file__ is not None
