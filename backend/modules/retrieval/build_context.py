
def context_build(retrived_data):

    chunks = []

    for number, chunk in enumerate(retrived_data, start=1):

        text = chunk["payload"]["text"]
        file_name = chunk["payload"]["metadata"]["file_name"]
        page_number = chunk["payload"]["metadata"]["page_numbers"]
        heading = chunk["payload"]["metadata"]["heading"]

        chunks.append({
            "retrived text" : text,
            "Evidence" : "E" + str(number),
            "text metadata" : {
                "file name" : file_name,
                "page_number" : page_number,
                "heading" : heading
            } 
        })

    return chunks
