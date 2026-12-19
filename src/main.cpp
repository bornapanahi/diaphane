// Diaphane: an LLM inference engine you can see through.
//
// Phase 0: this program only proves the build works.
// In Phase 1 it will load a model and generate text.

#include <iostream>  // std::cout, for printing text
#include <string>    // std::string, a piece of text

int main(int argc, char* argv[]) {
    // argv holds the words typed after the program name.
    // argv[0] is the program itself, so argv[1] is the first extra word.
    if (argc > 1 && std::string(argv[1]) == "--version") {
        std::cout << "diaphane 0.0.1\n";
        return 0;  // 0 means "everything went fine"
    }

    std::cout << "Diaphane: an LLM inference engine you can see through.\n";
    std::cout << "Nothing to run yet. Phase 1 adds the model.\n";
    return 0;
}
