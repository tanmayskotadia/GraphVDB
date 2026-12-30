// Compile against the snapshot headers from the version that wrote the file.
#include "snapshots.h"

int main(int argc, char** argv) {
    using namespace collections::snapshots;
    if (argc != 3) {
        std::cerr << "Usage: export_records <handle.gvdb> <output-directory>\n";
        return 2;
    }
    try {
        const fs::path source(argv[1]), directory(argv[2]);
        const auto handle=source.stem().string();
        require(validHandle(handle) && source.extension()==".gvdb","Expected a snapshot handle filename");
        auto loaded=decode(readFile(source),handle);
        const auto& collection=*loaded.collection;
        // Retain the full record block, including deleted ID and insertion history.
        auto bytes=encode(collection,collection.view(),{});
        const auto output=directory/source.filename();
        fs::create_directories(directory);
        writeFile(output,bytes); // Exclusive create, even if the caller picked the input directory.
        auto copy=decode(readFile(output),handle);
        if (!copy.tasks.empty() || encode(*copy.collection,copy.collection->view(),{})!=bytes)
            throw std::runtime_error("Export verification failed");
        auto data=copy.collection->snapshot();
        std::cout << data->rows.size() << " records, highest ID " << data->highestId << "\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
