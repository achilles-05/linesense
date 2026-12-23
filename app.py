"""LineSense: spot a production problem, find its cause, recommend a fix."""
import streamlit as st

st.set_page_config(page_title="LineSense", page_icon=":material/precision_manufacturing:", layout="wide")
st.navigation([
    st.Page("views/inspect_page.py", title="Inspect", icon=":material/photo_camera:", url_path="inspect", default=True),
    st.Page("views/line_page.py", title="Line", icon=":material/conveyor_belt:", url_path="line"),
    st.Page("views/diagnose_page.py", title="Diagnose", icon=":material/troubleshoot:", url_path="diagnose"),
    st.Page("views/results_page.py", title="Results", icon=":material/fact_check:", url_path="results"),
], position="top").run()
