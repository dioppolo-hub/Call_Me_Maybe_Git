from Parcer import Error, Parcer
from Encoder import encoder
from llm_sdk import Small_LLM_Model


def main():
	try:
		model = Small_LLM_Model()
		parce = Parcer()
		prompt, function = parce.parce()
		encoder(model, prompt, function)
	except Error as error:
		print(error)




if __name__ == "__main__":
	main()