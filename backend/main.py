from modules.modules_main import execuite_task
from modules.retrieval.cache_model import wake_gemma_model
file_path = "/Users/ganeshreddychinthalacheruvu/Documents/Projects/ARAGS/tests/ingestion_test_sample_pdfs/"

userid = "xyz"
user_type = None
session_id = "2345x5432"

def upload_document(file):

    file_location = file_path + file

    task = {
        "task" : "document",
        "task_type" : "document_ingestion",
        "parameters" : {
            "file_path" : file_location
        },
        "userid" : "xyz",
        "user_type" : "user",
        "session_id" : "2345x5432"
    }

    execuite_task(task)

def ask_arags(question):

    task = {
        "task" : "question",
            "userid" : "user_001",
            "user_type" : "registered",
            "session_id" : session_id,
            "question" : question
        
    }

    execuite_task(task)

def upload_and_ask_args(file, question):

    task = {
        "task" : "document+question",
        "task_type" : "document_ingestion",
        "parameters" : {
            "file_path" : file_path + file
        },
        "userid" : "xyz",
        "user_type" : "user",
        "session_id" : session_id,
        "question" : question
    }

    execuite_task(task)


if __name__ == "__main__":

    wake_gemma_model()
    
    print("===================================")
    print("         Welcome to ARAGS           ")        
    print("===================================")

    print("\nenter 'exit' or 'break', if you want to exit\n")

    while True:

        print("1. Ask ARAGS")
        print("2. Upload Document")
        print("3. Upload Document and Ask ARAGS")

        user_input = input("Enter Your Option: ")

        if user_input.lower == "exit" or user_input.lower == "break":
            break

        user_input = int(user_input)

        if user_input < 1 or user_input > 3:
            print("\n ** Please Enter Valid Input! **")
            continue

        if user_input == 1:
            user_question = input("\nAsk Your Question: ")
            ask_arags(user_question)

        elif user_input == 2:

            file = input("Enter File Name: ")

            upload_document(file)

        else:
            file = input("Enter File Name: ")

            question = input("Ask Your Question: ")

            upload_and_ask_args(file, question)