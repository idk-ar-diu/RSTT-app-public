import uvicorn

HOST = "127.0.0.1"
PORT = 8010


def main():
    print(f"Upload transcription app starting on http://{HOST}:{PORT}")
    uvicorn.run(
        "rstt.web.upload_app:app",
        host=HOST,
        port=PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
