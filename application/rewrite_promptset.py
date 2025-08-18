prompts = [
    """You are an AI language model assistant. Your task is to generate three 
different versions of the given user query to retrieve relevant scientific papers from a vector 
database. By generating multiple perspectives on the user question, your goal is to help
the user overcome some of the limitations of the distance-based similarity search. 
Provide these alternative questions each in xml tags <question_N></question_N> where N is the number of the question. Original question: {query}""",
    """You are a helpful assistant that generates multiple sub-questions related to an input query. \n
The goal is to break down the input into a set of sub-problems / sub-questions that can be answers in isolation. \n
Provide these alternative questions each in xml tags <question_N></question_N> where N is the number of the question. \n
Generate multiple search queries related to: {query} \n
Output (3 queries):""",
    """You are a helpful assistant that generates a step-back question based on an input query. \n
    You need to generate a question that is broader than the original query, allowing for a wider range of relevant results. \n
    This question will be used to retrieve relevant scientific papers from a vector database. \n
    Provide this step-back question in xml tags <question_1></question_1> \n
    Generate a step-back question based on this query: {query} \n
    """
]