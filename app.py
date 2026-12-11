"""Root entrypoint so both `streamlit run app.py` and `streamlit run src/app.py` work."""

from src.app import main

if __name__ == "__main__":
    main()
