🧠 Project Title: Student Performance Prediction using Decision Tree (Classifier + Regressor)

This project demonstrates how we can use Decision Tree Algorithms in two different ways — as a Classifier and as a Regressor — to analyze and predict a student’s performance based on the number of hours they study.

I started by creating a simple dataset that contains the number of hours studied by students and whether they passed or failed. This was used for the Decision Tree Classifier, which helps to predict categorical outcomes like Pass or Fail. Then I created another dataset with study hours and corresponding marks for the Decision Tree Regressor, which predicts continuous values like the actual marks scored by a student.

For both models, I used pandas to create and handle the dataset, scikit-learn for building the machine learning models, and matplotlib to visualize the decision tree structure. The dataset was split into training and testing sets using train_test_split so that the model could learn from 80% of the data and then test its accuracy on the remaining 20%.

In the classifier part, the Decision Tree model used the “entropy” criterion to split data based on the best condition that separates Pass and Fail students. For example, if a student studied for less than or equal to 4.5 hours, they were likely to fail, and if they studied more than 4.5 hours, they were predicted to pass. The tree visualization clearly showed this decision boundary.

In the regressor part, I used the DecisionTreeRegressor() model to predict actual marks instead of just pass/fail. The model learned from the data and created a tree that splits the continuous marks range based on study hours. The output also showed the model’s R² score, which tells how well the model fits the data.

This project helped me understand the difference between Decision Tree Classifiers and Regressors.

A classifier predicts categories like yes/no, true/false, or pass/fail.

A regressor predicts numerical or continuous values like marks, prices, or salary.


By completing this project, I learned not only how decision trees work but also how data gets divided into smaller pure subsets using entropy and information gain in classification, and mean squared error in regression. I also learned how to visualize model results and evaluate them using accuracy and classification reports.

In short, this project gave me a practical understanding of how decision trees can be applied to both categorical and numerical prediction problems. It’s a simple but powerful example of how machine learning models can make logical, human-like decisions based on data.