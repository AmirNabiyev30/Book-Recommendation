import requests
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"


def fetch_books(query: str) -> list[dict]:
    params = {"limit": 25}
    if query.strip():
        params["query"] = query
    response = requests.get(
        f"{API_BASE_URL}/books",
        params=params,
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["books"]


def fetch_recommendations(selected_isbns: list[str], top_k: int) -> list[dict]:
    response = requests.post(
        f"{API_BASE_URL}/recommendations",
        json={"selected_isbns": selected_isbns, "top_k": top_k},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["recommendations"]


def fetch_evaluation(top_k: int) -> dict:
    response = requests.get(
        f"{API_BASE_URL}/evaluation",
        params={"top_k": top_k},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="Book Recommendation System", layout="wide")
st.title("Book Recommendation System")
st.write("Search the catalog, choose books you like, and get recommendations from the API.")

if "selected_books" not in st.session_state:
    st.session_state.selected_books = {}

search_query = st.text_input("Search by title, author, or ISBN", value="Harry Potter")
top_k = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)

try:
    search_results = fetch_books(search_query)
except requests.RequestException as exc:
    st.error(f"Could not reach the backend API: {exc}")
    st.stop()

book_options = {
    f"{book['title']} by {book['author']} ({book['isbn']})": book for book in search_results
}
selected_labels = st.multiselect("Choose books you like", options=list(book_options.keys()))

for label in selected_labels:
    book = book_options[label]
    st.session_state.selected_books[book["isbn"]] = book

selected_books = list(st.session_state.selected_books.values())

if st.button("Clear selected books"):
    st.session_state.selected_books = {}
    selected_books = []

if selected_books:
    st.subheader("Selected Books")
    for book in selected_books:
        st.write(f"- {book['title']} by {book['author']} ({book['isbn']})")

if st.button("Get Recommendations", type="primary"):
    if not selected_books:
        st.warning("Select at least one book to generate recommendations.")
    else:
        try:
            recommendations = fetch_recommendations(
                selected_isbns=[book["isbn"] for book in selected_books],
                top_k=top_k,
            )
        except requests.HTTPError as exc:
            detail = ""
            if exc.response is not None:
                try:
                    detail = exc.response.json().get("detail", "")
                except ValueError:
                    detail = exc.response.text
            st.error(detail or f"Recommendation request failed: {exc}")
        except requests.RequestException as exc:
            st.error(f"Could not reach the backend API: {exc}")
        else:
            st.subheader("Recommendations")
            for book in recommendations:
                st.write(
                    f"**{book['title']}** by {book['author']} "
                    f"({book['isbn']})  \nScore: {book['score']}"
                )

st.divider()
st.subheader("Offline Evaluation")
st.caption("Uses the saved trained model against a deterministic test split.")

if st.button("Run Precision / Recall Evaluation"):
    try:
        evaluation = fetch_evaluation(top_k=top_k)
    except requests.HTTPError as exc:
        detail = ""
        if exc.response is not None:
            try:
                detail = exc.response.json().get("detail", "")
            except ValueError:
                detail = exc.response.text
        st.error(detail or f"Evaluation request failed: {exc}")
    except requests.RequestException as exc:
        st.error(f"Could not reach the backend API: {exc}")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric(f"Precision@{evaluation['top_k']}", evaluation["precision_at_k"])
        col2.metric(f"Recall@{evaluation['top_k']}", evaluation["recall_at_k"])
        col3.metric("Evaluated Users", evaluation["evaluated_users"])
        st.info(evaluation["note"])
