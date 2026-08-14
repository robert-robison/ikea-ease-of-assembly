https://ikea.greg.technology/ is a site that has compiled 20k+ ikea products and estimated how long they should take. Matt and I scraped the data and put them into a CSV. The goal of this datathon is to estimate the "ease-of-assembly" on a scale of 1-5 with 5 being the easiest. I have provided a training data with all the columns available on the site plus a few extras. The testing data contains similar data, but without the "ease" column. Let's see who can get the lowest MAE on this using whatever methods you come up with. 

* Data dictionary provided in box giving my best guess as to what each field is 
* Training and test CSVs in Box 
* Please submit your answers in the submission folder as a CSV with the fields "id" (string) and "ease" (float) for your predictions on ease-of-assembly.  Name the file {your_name}.csv
